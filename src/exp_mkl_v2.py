"""MKL v2: IRLS Huber-Weighted Kernel Ridge, Nonlinear ARD (LGBM-Gain + Ridge) Feature Weighting,
Multi-Scale Laplacian + Matérn-3/2 + Multi-Scale Haversine + Address & Text TF-IDF Kernels,
V5 Text-Area Features, and Clean Deterministic MKL (zero meta-features) — strictly on 5-fold CV (dev_df).
"""
import json
import pickle
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import haversine_distances
from sklearn.svm import SVR
from lightgbm import LGBMRegressor

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE
from linear_features import LinearKernelFeatureBuilder

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v4.pkl"
EARTH_RADIUS_KM = 6371.0

META_PREFIXES = (
    "knn_", "nn1_", "nn5_", "same_bldg_", "te_", "oof_", "text_nn1_", "text_knn_",
)


def extract_v5_text_area_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic V5 features comparing m2 values mentioned in text vs structured area."""
    areas = df["area"].astype(float).values
    texts = df["text"].fillna("").astype(str).values
    n_areas, log_max_r, log_min_r, closest_diff, mismatch_15 = [], [], [], [], []
    for a, t in zip(areas, texts):
        matches = re.findall(r"(\d+(?:[.,]\d+)?)\s*(?:m2|m²|m\s*2)\b", t.lower())
        vals = []
        for m in matches:
            try:
                v = float(m.replace(",", "."))
                if 10.0 <= v <= 400.0:
                    vals.append(v)
            except ValueError:
                pass
        n_areas.append(float(len(vals)))
        if vals:
            mx, mn = max(vals), min(vals)
            cl = min(vals, key=lambda v: abs(v - a))
            log_max_r.append(float(np.log(np.clip(mx / max(a, 1.0), 0.25, 4.0))))
            log_min_r.append(float(np.log(np.clip(mn / max(a, 1.0), 0.25, 4.0))))
            cd = (cl - a) / max(a, 1.0)
            closest_diff.append(float(np.clip(cd, -1.0, 1.0)))
            mismatch_15.append(1.0 if abs(cd) > 0.15 else 0.0)
        else:
            log_max_r.append(0.0)
            log_min_r.append(0.0)
            closest_diff.append(0.0)
            mismatch_15.append(0.0)
    return pd.DataFrame(
        {
            "v5_text_n_areas": n_areas,
            "v5_log_max_area_ratio": log_max_r,
            "v5_log_min_area_ratio": log_min_r,
            "v5_closest_area_diff": closest_diff,
            "v5_area_mismatch_15": mismatch_15,
        },
        index=df.index,
    )


def fit_predict_huber_krr(
    K_tr: np.ndarray,
    y_tr: np.ndarray,
    K_va: np.ndarray,
    alpha: float = 0.18,
    delta: float = 0.08,
    n_iter: int = 7,
) -> np.ndarray:
    """Iteratively Reweighted Least Squares (IRLS) Huber-loss Kernel Ridge Regression.
    Minimizes sum_i huber_delta(y_i - f(x_i)) + (alpha/2) * ||f||_K^2.
    """
    n = len(y_tr)
    w = np.ones(n, dtype=np.float64)
    c = None
    for _ in range(n_iter):
        A = K_tr.copy()
        A[np.diag_indices(n)] += alpha / np.maximum(w, 1e-4)
        cf = cho_factor(A, lower=True, check_finite=False)
        c = cho_solve(cf, y_tr, check_finite=False)
        pred_tr = K_tr @ c
        resid = np.abs(y_tr - pred_tr)
        w = np.where(resid <= delta, 1.0, delta / np.maximum(resid, 1e-8))
    return K_va @ c


def compute_hybrid_ard_weights(
    X_tr: np.ndarray,
    y_tr_c: np.ndarray,
    lgbm_frac: float = 0.5,
    power: float = 0.45,
    floor: float = 0.08,
    seed: int = 42,
) -> np.ndarray:
    """Strictly fold-internal nonlinear ARD feature weights combining
    Ridge + Pearson corr + Huber-LGBM gain importance.
    """
    r = Ridge(alpha=150.0).fit(X_tr, y_tr_c)
    w_r = np.abs(r.coef_)
    w_r = w_r / (np.mean(w_r) + 1e-12)

    corr = np.abs(np.corrcoef(X_tr.T, y_tr_c)[:-1, -1])
    corr = np.where(np.isfinite(corr), corr, 0.0)
    corr = corr / (np.mean(corr) + 1e-12)
    w_lin = 0.65 * w_r + 0.35 * corr

    if lgbm_frac > 0.0:
        lgb = LGBMRegressor(
            objective="huber",
            alpha=0.12,
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=24,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_lambda=3.0,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )
        lgb.fit(X_tr, y_tr_c)
        imp = lgb.booster_.feature_importance(importance_type="gain").astype(np.float64)
        imp = imp / (np.mean(imp) + 1e-12)
        raw = (1.0 - lgbm_frac) * w_lin + lgbm_frac * imp
    else:
        raw = w_lin

    w = np.power(raw + floor, power)
    return w / np.mean(w)


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values
    v5_all = extract_v5_text_area_features(dev_df)
    corpus_all = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values
    addr_all = dev_df["address"].fillna("").values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)

    # Prebuild fold blocks once
    print("Precomputing MKL v2 fold blocks (V4+V5+OHE, Clean-Deterministic, ARD weights, Geo, Address+Text TF-IDF)...", flush=True)
    folds_data = []
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean

        X_tr_num_v5 = pd.concat([fc["X_tr_num"].reset_index(drop=True), v5_all.iloc[tr_idx].reset_index(drop=True)], axis=1)
        X_va_num_v5 = pd.concat([fc["X_va_num"].reset_index(drop=True), v5_all.iloc[va_idx].reset_index(drop=True)], axis=1)

        # Full V4+V5+OHE
        fb_full = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=20,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_full = fb_full.fit_transform(X_tr_num_v5, fc["X_tr_cat"].reset_index(drop=True), y_tr_log)
        X_va_full = fb_full.transform(X_va_num_v5, fc["X_va_cat"].reset_index(drop=True))

        # Clean Deterministic view (ZERO knn_/te_/oof_ meta-features -> high diversity!)
        clean_cols = [c for c in X_tr_num_v5.columns if not any(c.startswith(p) for p in META_PREFIXES)]
        fb_clean = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=15,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_clean = fb_clean.fit_transform(X_tr_num_v5[clean_cols], fc["X_tr_cat"].reset_index(drop=True), y_tr_log)
        X_va_clean = fb_clean.transform(X_va_num_v5[clean_cols], fc["X_va_cat"].reset_index(drop=True))

        # Compute both linear-only and hybrid LGBM+Ridge ARD weights strictly on fold_train
        w_lin = compute_hybrid_ard_weights(X_tr_full, y_tr_c, lgbm_frac=0.0, power=0.35, floor=0.22, seed=RANDOM_STATE + fold_idx)
        w_hyb50 = compute_hybrid_ard_weights(X_tr_full, y_tr_c, lgbm_frac=0.50, power=0.45, floor=0.10, seed=RANDOM_STATE + fold_idx)
        w_hyb75 = compute_hybrid_ard_weights(X_tr_full, y_tr_c, lgbm_frac=0.75, power=0.50, floor=0.08, seed=RANDOM_STATE + fold_idx)
        w_clean = compute_hybrid_ard_weights(X_tr_clean, y_tr_c, lgbm_frac=0.65, power=0.45, floor=0.08, seed=RANDOM_STATE + 100 + fold_idx)

        # Pairwise weighted L1 and L2 distances
        def l1_dist(A, B, w):
            return cdist(A * w[None, :], B * w[None, :], metric="cityblock") / A.shape[1]

        def l2_dist(A, B, w):
            sq = np.sqrt(w)[None, :]
            return cdist(A * sq, B * sq, metric="euclidean") / np.sqrt(A.shape[1])

        D_l1_lin_tr = l1_dist(X_tr_full, X_tr_full, w_lin)
        D_l1_lin_va = l1_dist(X_va_full, X_tr_full, w_lin)

        D_l1_h50_tr = l1_dist(X_tr_full, X_tr_full, w_hyb50)
        D_l1_h50_va = l1_dist(X_va_full, X_tr_full, w_hyb50)

        D_l1_h75_tr = l1_dist(X_tr_full, X_tr_full, w_hyb75)
        D_l1_h75_va = l1_dist(X_va_full, X_tr_full, w_hyb75)

        D_l2_h50_tr = l2_dist(X_tr_full, X_tr_full, w_hyb50)
        D_l2_h50_va = l2_dist(X_va_full, X_tr_full, w_hyb50)

        D_l1_cln_tr = l1_dist(X_tr_clean, X_tr_clean, w_clean)
        D_l1_cln_va = l1_dist(X_va_clean, X_tr_clean, w_clean)

        # Exact Haversine distance (km)
        c_tr = np.radians(fc["X_tr_num"][["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_va = np.radians(fc["X_va_num"][["gps_lat", "gps_lon"]].values.astype(np.float64))
        D_geo_tr = haversine_distances(c_tr, c_tr) * EARTH_RADIUS_KM
        D_geo_va = haversine_distances(c_va, c_tr) * EARTH_RADIUS_KM

        # TF-IDF Cosine kernels: Word(1,2) + Char(3,4) + Address-only!
        wvec = TfidfVectorizer(max_features=22000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        W_tr, W_va = wvec.fit_transform(corpus_all[tr_idx]), wvec.transform(corpus_all[va_idx])
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=22000, min_df=5, sublinear_tf=True)
        C_tr, C_va = cvec.fit_transform(corpus_all[tr_idx]), cvec.transform(corpus_all[va_idx])
        avec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=2, sublinear_tf=True)
        A_tr, A_va = avec.fit_transform(addr_all[tr_idx]), avec.transform(addr_all[va_idx])

        K_txt_tr = 0.6 * (W_tr @ W_tr.T).toarray() + 0.4 * (C_tr @ C_tr.T).toarray()
        K_txt_va = 0.6 * (W_va @ W_tr.T).toarray() + 0.4 * (C_va @ C_tr.T).toarray()
        K_addr_tr = (A_tr @ A_tr.T).toarray()
        K_addr_va = (A_va @ A_tr.T).toarray()

        K_lin_tr = (X_tr_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_va = (X_va_full @ X_tr_full.T) / X_tr_full.shape[1]

        folds_data.append(
            dict(
                tr_idx=tr_idx, va_idx=va_idx, y_tr_c=y_tr_c, y_mean=y_mean, area_va=area_dev[va_idx],
                D_l1_lin_tr=D_l1_lin_tr, D_l1_lin_va=D_l1_lin_va,
                D_l1_h50_tr=D_l1_h50_tr, D_l1_h50_va=D_l1_h50_va,
                D_l1_h75_tr=D_l1_h75_tr, D_l1_h75_va=D_l1_h75_va,
                D_l2_h50_tr=D_l2_h50_tr, D_l2_h50_va=D_l2_h50_va,
                D_l1_cln_tr=D_l1_cln_tr, D_l1_cln_va=D_l1_cln_va,
                D_geo_tr=D_geo_tr, D_geo_va=D_geo_va,
                K_txt_tr=K_txt_tr, K_txt_va=K_txt_va,
                K_addr_tr=K_addr_tr, K_addr_va=K_addr_va,
                K_lin_tr=K_lin_tr, K_lin_va=K_lin_va,
            )
        )
    print(f"Precomputation done in {time.time() - t0:.1f}s", flush=True)

    def eval_experiment(label, fn):
        et = time.time()
        oof = np.zeros(len(y_dev))
        for fd in folds_data:
            p_c = fn(fd)
            oof[fd["va_idx"]] = np.exp(np.clip(p_c + fd["y_mean"], 9.5, 13.5)) * fd["area_va"]
        sc = mape(y_dev, oof)
        print(f"  {label:40s}: {sc:.3f}% ({time.time() - et:.1f}s)", flush=True)
        return sc, oof

    print("\n=== Controlled MKL v2 Ablation (5-Fold CV on dev_df) ===")

    # 1. Baseline MKL v1 (L2 KRR + linear ARD weights)
    def mkl_v1(fd):
        Ktr = np.exp(-2.24 * fd["D_l1_lin_tr"]) + 0.28 * np.exp(-1.20 * fd["D_geo_tr"]) + 0.34 * fd["K_txt_tr"] + 0.10 * fd["K_lin_tr"]
        Kva = np.exp(-2.24 * fd["D_l1_lin_va"]) + 0.28 * np.exp(-1.20 * fd["D_geo_va"]) + 0.34 * fd["K_txt_va"] + 0.10 * fd["K_lin_va"]
        return KernelRidge(alpha=0.18, kernel="precomputed").fit(Ktr, fd["y_tr_c"]).predict(Kva)

    eval_experiment("1. MKL v1 (L2 KRR, ridge_corr weights)", mkl_v1)

    # 2. IRLS Huber-KRR on exact same MKL v1 kernel!
    for delta in [0.05, 0.08, 0.12]:
        def mk_huber(d=delta):
            def _f(fd):
                Ktr = np.exp(-2.24 * fd["D_l1_lin_tr"]) + 0.28 * np.exp(-1.20 * fd["D_geo_tr"]) + 0.34 * fd["K_txt_tr"] + 0.10 * fd["K_lin_tr"]
                Kva = np.exp(-2.24 * fd["D_l1_lin_va"]) + 0.28 * np.exp(-1.20 * fd["D_geo_va"]) + 0.34 * fd["K_txt_va"] + 0.10 * fd["K_lin_va"]
                return fit_predict_huber_krr(Ktr, fd["y_tr_c"], Kva, alpha=0.18, delta=d, n_iter=7)
            return _f
        eval_experiment(f"2. IRLS Huber-KRR (MKL v1, delta={delta})", mk_huber())

    # 3. Hybrid Nonlinear ARD Weights (LGBM-gain + Ridge)
    def mkl_h50_l2(fd):
        Ktr = np.exp(-2.24 * fd["D_l1_h50_tr"]) + 0.28 * np.exp(-1.20 * fd["D_geo_tr"]) + 0.34 * fd["K_txt_tr"] + 0.10 * fd["K_lin_tr"]
        Kva = np.exp(-2.24 * fd["D_l1_h50_va"]) + 0.28 * np.exp(-1.20 * fd["D_geo_va"]) + 0.34 * fd["K_txt_va"] + 0.10 * fd["K_lin_va"]
        return KernelRidge(alpha=0.18, kernel="precomputed").fit(Ktr, fd["y_tr_c"]).predict(Kva)

    def mkl_h50_huber(fd):
        Ktr = np.exp(-2.24 * fd["D_l1_h50_tr"]) + 0.28 * np.exp(-1.20 * fd["D_geo_tr"]) + 0.34 * fd["K_txt_tr"] + 0.10 * fd["K_lin_tr"]
        Kva = np.exp(-2.24 * fd["D_l1_h50_va"]) + 0.28 * np.exp(-1.20 * fd["D_geo_va"]) + 0.34 * fd["K_txt_va"] + 0.10 * fd["K_lin_va"]
        return fit_predict_huber_krr(Ktr, fd["y_tr_c"], Kva, alpha=0.18, delta=0.08, n_iter=7)

    def mkl_h75_huber(fd):
        Ktr = np.exp(-2.24 * fd["D_l1_h75_tr"]) + 0.28 * np.exp(-1.20 * fd["D_geo_tr"]) + 0.34 * fd["K_txt_tr"] + 0.10 * fd["K_lin_tr"]
        Kva = np.exp(-2.24 * fd["D_l1_h75_va"]) + 0.28 * np.exp(-1.20 * fd["D_geo_va"]) + 0.34 * fd["K_txt_va"] + 0.10 * fd["K_lin_va"]
        return fit_predict_huber_krr(Ktr, fd["y_tr_c"], Kva, alpha=0.18, delta=0.08, n_iter=7)

    eval_experiment("3a. MKL + Hybrid ARD 50% LGBM (L2 KRR)", mkl_h50_l2)
    eval_experiment("3b. MKL + Hybrid ARD 50% LGBM (Huber)", mkl_h50_huber)
    eval_experiment("3c. MKL + Hybrid ARD 75% LGBM (Huber)", mkl_h75_huber)

    # 4. Multi-Scale MKL v2 (+ Matérn-3/2 + Multi-Scale Geo + Address TF-IDF)
    def mkl_v2_huber(fd):
        s3_tr = np.sqrt(3.0) * fd["D_l2_h50_tr"] / 1.4
        s3_va = np.sqrt(3.0) * fd["D_l2_h50_va"] / 1.4
        K_mat_tr = (1.0 + s3_tr) * np.exp(-s3_tr)
        K_mat_va = (1.0 + s3_va) * np.exp(-s3_va)
        Ktr = (
            0.70 * np.exp(-2.8 * fd["D_l1_h75_tr"])
            + 0.45 * np.exp(-1.1 * fd["D_l1_h75_tr"])
            + 0.25 * K_mat_tr
            + 0.18 * np.exp(-3.5 * fd["D_geo_tr"])
            + 0.18 * np.exp(-0.6 * fd["D_geo_tr"])
            + 0.28 * fd["K_txt_tr"]
            + 0.15 * fd["K_addr_tr"]
            + 0.08 * fd["K_lin_tr"]
        )
        Kva = (
            0.70 * np.exp(-2.8 * fd["D_l1_h75_va"])
            + 0.45 * np.exp(-1.1 * fd["D_l1_h75_va"])
            + 0.25 * K_mat_va
            + 0.18 * np.exp(-3.5 * fd["D_geo_va"])
            + 0.18 * np.exp(-0.6 * fd["D_geo_va"])
            + 0.28 * fd["K_txt_va"]
            + 0.15 * fd["K_addr_va"]
            + 0.08 * fd["K_lin_va"]
        )
        return fit_predict_huber_krr(Ktr, fd["y_tr_c"], Kva, alpha=0.20, delta=0.08, n_iter=7)

    eval_experiment("4. Multi-Scale MKL v2 (Huber-KRR)", mkl_v2_huber)

    # 5. Clean Deterministic MKL (ZERO knn_/te_/oof_ meta-features -> high diversity!)
    def mkl_clean_huber(fd):
        Ktr = (
            np.exp(-2.2 * fd["D_l1_cln_tr"])
            + 0.45 * np.exp(-3.0 * fd["D_geo_tr"])
            + 0.35 * np.exp(-0.6 * fd["D_geo_tr"])
            + 0.40 * fd["K_txt_tr"]
            + 0.25 * fd["K_addr_tr"]
        )
        Kva = (
            np.exp(-2.2 * fd["D_l1_cln_va"])
            + 0.45 * np.exp(-3.0 * fd["D_geo_va"])
            + 0.35 * np.exp(-0.6 * fd["D_geo_va"])
            + 0.40 * fd["K_txt_va"]
            + 0.25 * fd["K_addr_va"]
        )
        return fit_predict_huber_krr(Ktr, fd["y_tr_c"], Kva, alpha=0.18, delta=0.08, n_iter=7)

    _, oof_clean = eval_experiment("5. Clean Deterministic MKL (Huber-KRR)", mkl_clean_huber)

    # Check error correlation of Clean Deterministic MKL with TabICL & LGBM
    prev = dict(np.load(CACHE_DIR / "holdout_verification_4paradigm.npz"))
    err_c = (oof_clean - y_dev) / y_dev
    err_icl = (prev["P_oof"][:, 0] - y_dev) / y_dev
    err_lgb = (prev["P_oof"][:, 2] - y_dev) / y_dev
    print(f"   -> Clean MKL error corr with TabICLv2: {np.corrcoef(err_c, err_icl)[0,1]:.3f} | with LGBM: {np.corrcoef(err_c, err_lgb)[0,1]:.3f}")


if __name__ == "__main__":
    main()
