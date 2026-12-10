"""Strict Zero-Leakage Locked Holdout Verification (750 untouched rows) for the 4 tuned MKL v2 models:
  - KRR_MKL_v2_ARD
  - HuberKRR_MKL_v2_ARD
  - SVR_MKL_v2_ARD
  - HuberKRR_Clean_MKL_v2

And full ensemble comparison:
  - Existing 4-Paradigm Ensemble (TabICLv2 + GBDTs + DAE + ResNet)
  - 5-Paradigm Ensemble v1 (+ MKL v1)
  - 5-Paradigm Ensemble v2 (+ MKL v2 & Clean MKL v2)
"""
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import haversine_distances
from sklearn.svm import SVR

from data import (
    load_labeled_data,
    make_dev_holdout_split,
    make_cv_folds,
    mape,
    RANDOM_STATE,
)
from features import RichFeatureBuilderV2
from linear_features import LinearKernelFeatureBuilder
from exp_mkl_v2 import (
    extract_v5_text_area_features,
    fit_predict_huber_krr,
    compute_hybrid_ard_weights,
    META_PREFIXES,
    EARTH_RADIUS_KM,
)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
MKL_V2_MODELS = [
    "KRR_MKL_v2_ARD",
    "HuberKRR_MKL_v2_ARD",
    "SVR_MKL_v2_ARD",
    "HuberKRR_Clean_MKL_v2",
]


def fit_geometric_simplex_mape(P: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    n_models = P.shape[1]
    logP = np.log(np.maximum(P, 1.0))

    def loss_fn(params):
        raw_w = params[:n_models]
        e_w = np.exp(raw_w - np.max(raw_w))
        w = e_w / np.sum(e_w)
        c = params[n_models]
        return mape(y, c * np.exp(logP @ w))

    x0 = np.zeros(n_models + 1)
    x0[-1] = 0.99
    res = minimize(loss_fn, x0, method="Powell", options={"maxiter": 6000, "ftol": 1e-7})
    raw_w = res.x[:n_models]
    e_w = np.exp(raw_w - np.max(raw_w))
    w = e_w / np.sum(e_w)
    c = float(res.x[n_models])
    return w, c


def predict_geometric_blend(P: np.ndarray, w: np.ndarray, c: float) -> np.ndarray:
    return c * np.exp(np.log(np.maximum(P, 1.0)) @ w)


def main():
    t0 = time.time()
    labeled_df = load_labeled_data()
    dev_df, holdout_df = make_dev_holdout_split(labeled_df)
    folds = make_cv_folds(dev_df, n_splits=5, random_state=RANDOM_STATE)

    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values
    y_ho = holdout_df["price"].values
    area_ho = holdout_df["area"].values

    v5_dev = extract_v5_text_area_features(dev_df)
    v5_ho = extract_v5_text_area_features(holdout_df)

    corpus_dev = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values
    corpus_ho = (holdout_df["address"].fillna("") + " " + holdout_df["text"].fillna("")).values
    addr_dev = dev_df["address"].fillna("").values
    addr_ho = holdout_df["address"].fillna("").values

    with open(CACHE_DIR / "best_mkl_v2_params.json") as f:
        mp = json.load(f)

    oof = {m: np.zeros(len(dev_df)) for m in MKL_V2_MODELS}
    ho_log_sum = {m: np.zeros(len(holdout_df)) for m in MKL_V2_MODELS}

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ft = time.time()
        fold_train = dev_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = dev_df.iloc[va_idx].reset_index(drop=True)

        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean
        area_va = area_dev[va_idx]

        # Fit RichFeatureBuilderV2 strictly on fold_train
        fb_v4 = RichFeatureBuilderV2(random_state=RANDOM_STATE + fold_idx)
        X_tr_num, X_tr_cat = fb_v4.fit_transform_train(fold_train, fold_train["price"])
        X_va_num, X_va_cat = fb_v4.transform(fold_val)
        X_ho_num, X_ho_cat = fb_v4.transform(holdout_df)

        # Append deterministic V5 text-area features
        X_tr_num_v5 = pd.concat([X_tr_num.reset_index(drop=True), v5_dev.iloc[tr_idx].reset_index(drop=True)], axis=1)
        X_va_num_v5 = pd.concat([X_va_num.reset_index(drop=True), v5_dev.iloc[va_idx].reset_index(drop=True)], axis=1)
        X_ho_num_v5 = pd.concat([X_ho_num.reset_index(drop=True), v5_ho.reset_index(drop=True)], axis=1)

        # Full V4+V5+OHE view
        fb_full = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=20,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_full = fb_full.fit_transform(X_tr_num_v5, X_tr_cat.reset_index(drop=True), y_tr_log)
        X_va_full = fb_full.transform(X_va_num_v5, X_va_cat.reset_index(drop=True))
        X_ho_full = fb_full.transform(X_ho_num_v5, X_ho_cat.reset_index(drop=True))

        # Clean Deterministic view (ZERO meta-features)
        clean_cols = [c for c in X_tr_num_v5.columns if not any(c.startswith(p) for p in META_PREFIXES)]
        fb_clean = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=15,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_cln = fb_clean.fit_transform(X_tr_num_v5[clean_cols], X_tr_cat.reset_index(drop=True), y_tr_log)
        X_va_cln = fb_clean.transform(X_va_num_v5[clean_cols], X_va_cat.reset_index(drop=True))
        X_ho_cln = fb_clean.transform(X_ho_num_v5[clean_cols], X_ho_cat.reset_index(drop=True))

        # Hybrid Nonlinear ARD Weights strictly on fold_train
        w_h75 = compute_hybrid_ard_weights(X_tr_full, y_tr_c, lgbm_frac=0.75, power=0.50, floor=0.08, seed=RANDOM_STATE + fold_idx)
        w_cln = compute_hybrid_ard_weights(X_tr_cln, y_tr_c, lgbm_frac=0.65, power=0.45, floor=0.08, seed=RANDOM_STATE + 100 + fold_idx)

        D_h75_tr = cdist(X_tr_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]
        D_h75_va = cdist(X_va_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]
        D_h75_ho = cdist(X_ho_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]

        D_cln_tr = cdist(X_tr_cln * w_cln[None, :], X_tr_cln * w_cln[None, :], metric="cityblock") / X_tr_cln.shape[1]
        D_cln_va = cdist(X_va_cln * w_cln[None, :], X_tr_cln * w_cln[None, :], metric="cityblock") / X_tr_cln.shape[1]
        D_cln_ho = cdist(X_ho_cln * w_cln[None, :], X_tr_cln * w_cln[None, :], metric="cityblock") / X_tr_cln.shape[1]

        # Haversine Geo distance (km)
        c_tr = np.radians(X_tr_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_va = np.radians(X_va_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_ho = np.radians(X_ho_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        D_geo_tr = haversine_distances(c_tr, c_tr) * EARTH_RADIUS_KM
        D_geo_va = haversine_distances(c_va, c_tr) * EARTH_RADIUS_KM
        D_geo_ho = haversine_distances(c_ho, c_tr) * EARTH_RADIUS_KM

        # TF-IDF Cosine kernels strictly on fold_train
        wvec = TfidfVectorizer(max_features=22000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        W_tr, W_va, W_ho = wvec.fit_transform(corpus_dev[tr_idx]), wvec.transform(corpus_dev[va_idx]), wvec.transform(corpus_ho)
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=22000, min_df=5, sublinear_tf=True)
        C_tr, C_va, C_ho = cvec.fit_transform(corpus_dev[tr_idx]), cvec.transform(corpus_dev[va_idx]), cvec.transform(corpus_ho)
        avec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=2, sublinear_tf=True)
        A_tr, A_va, A_ho = avec.fit_transform(addr_dev[tr_idx]), avec.transform(addr_dev[va_idx]), avec.transform(addr_ho)

        K_txt_tr = 0.6 * (W_tr @ W_tr.T).toarray() + 0.4 * (C_tr @ C_tr.T).toarray()
        K_txt_va = 0.6 * (W_va @ W_tr.T).toarray() + 0.4 * (C_va @ C_tr.T).toarray()
        K_txt_ho = 0.6 * (W_ho @ W_tr.T).toarray() + 0.4 * (C_ho @ C_tr.T).toarray()

        K_addr_tr = (A_tr @ A_tr.T).toarray()
        K_addr_va = (A_va @ A_tr.T).toarray()
        K_addr_ho = (A_ho @ A_tr.T).toarray()

        K_lin_tr = (X_tr_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_va = (X_va_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_ho = (X_ho_full @ X_tr_full.T) / X_tr_full.shape[1]

        def make_K(p, clean=False):
            Dtr, Dva, Dho = (D_cln_tr, D_cln_va, D_cln_ho) if clean else (D_h75_tr, D_h75_va, D_h75_ho)
            Ktr = (
                np.exp(-p["gamma_lap1"] * Dtr) + p["w_lap2"] * np.exp(-p["gamma_lap2"] * Dtr)
                + p["w_geo1"] * np.exp(-p["gamma_geo1"] * D_geo_tr) + p["w_geo2"] * np.exp(-p["gamma_geo2"] * D_geo_tr)
                + p["w_txt"] * K_txt_tr + p["w_addr"] * K_addr_tr
            )
            Kva = (
                np.exp(-p["gamma_lap1"] * Dva) + p["w_lap2"] * np.exp(-p["gamma_lap2"] * Dva)
                + p["w_geo1"] * np.exp(-p["gamma_geo1"] * D_geo_va) + p["w_geo2"] * np.exp(-p["gamma_geo2"] * D_geo_va)
                + p["w_txt"] * K_txt_va + p["w_addr"] * K_addr_va
            )
            Kho = (
                np.exp(-p["gamma_lap1"] * Dho) + p["w_lap2"] * np.exp(-p["gamma_lap2"] * Dho)
                + p["w_geo1"] * np.exp(-p["gamma_geo1"] * D_geo_ho) + p["w_geo2"] * np.exp(-p["gamma_geo2"] * D_geo_ho)
                + p["w_txt"] * K_txt_ho + p["w_addr"] * K_addr_ho
            )
            if not clean and p.get("w_lin", 0.0) > 0.0:
                Ktr = Ktr + p["w_lin"] * K_lin_tr
                Kva = Kva + p["w_lin"] * K_lin_va
                Kho = Kho + p["w_lin"] * K_lin_ho
            return Ktr, Kva, Kho

        def record(name, p_va_c, p_ho_c):
            oof[name][va_idx] = np.exp(np.clip(p_va_c + y_mean, 9.5, 13.5)) * area_va
            ho_log_sum[name] += np.clip(p_ho_c + y_mean, 9.5, 13.5)

        # 1. KRR_MKL_v2_ARD
        p = mp["KRR_MKL_v2_ARD"]
        Ktr, Kva, Kho = make_K(p, clean=False)
        m = KernelRidge(alpha=p["alpha"], kernel="precomputed").fit(Ktr, y_tr_c)
        record("KRR_MKL_v2_ARD", m.predict(Kva), m.predict(Kho))

        # 2. HuberKRR_MKL_v2_ARD
        p = mp["HuberKRR_MKL_v2_ARD"]
        Ktr, Kva, Kho = make_K(p, clean=False)
        K_both = np.vstack([Kva, Kho])
        pred_both = fit_predict_huber_krr(Ktr, y_tr_c, K_both, alpha=p["alpha"], delta=p["delta"], n_iter=7)
        record("HuberKRR_MKL_v2_ARD", pred_both[:len(va_idx)], pred_both[len(va_idx):])

        # 3. SVR_MKL_v2_ARD
        p = mp["SVR_MKL_v2_ARD"]
        Ktr, Kva, Kho = make_K(p, clean=False)
        m = SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"]).fit(Ktr, y_tr_c)
        record("SVR_MKL_v2_ARD", m.predict(Kva), m.predict(Kho))

        # 4. HuberKRR_Clean_MKL_v2
        p = mp["HuberKRR_Clean_MKL_v2"]
        Ktr, Kva, Kho = make_K(p, clean=True)
        K_both = np.vstack([Kva, Kho])
        pred_both = fit_predict_huber_krr(Ktr, y_tr_c, K_both, alpha=p["alpha"], delta=p["delta"], n_iter=7)
        record("HuberKRR_Clean_MKL_v2", pred_both[:len(va_idx)], pred_both[len(va_idx):])

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"KRR_v2: {mape(y_dev[va_idx], oof['KRR_MKL_v2_ARD'][va_idx]):.3f}% | "
            f"HuberKRR_v2: {mape(y_dev[va_idx], oof['HuberKRR_MKL_v2_ARD'][va_idx]):.3f}% | "
            f"SVR_v2: {mape(y_dev[va_idx], oof['SVR_MKL_v2_ARD'][va_idx]):.3f}% | "
            f"Clean_v2: {mape(y_dev[va_idx], oof['HuberKRR_Clean_MKL_v2'][va_idx]):.3f}%",
            flush=True,
        )

    ho_preds = {m: np.exp(ho_log_sum[m] / 5.0) * area_ho for m in MKL_V2_MODELS}
    np.savez(
        CACHE_DIR / "holdout_verification_mkl_v2.npz",
        **{f"oof_{m}": oof[m] for m in MKL_V2_MODELS},
        **{f"ho_{m}": ho_preds[m] for m in MKL_V2_MODELS},
    )

    print("\n================ MKL v2 SINGLE-MODEL RESULTS (5-FOLD CV vs LOCKED HOLDOUT) ================")
    for m in MKL_V2_MODELS:
        cv_sc = mape(y_dev, oof[m])
        ho_sc = mape(y_ho, ho_preds[m])
        res_c = minimize(lambda c: mape(y_dev, c[0] * oof[m]), [0.99], method="Nelder-Mead")
        ho_cal = mape(y_ho, float(res_c.x[0]) * ho_preds[m])
        print(f"  {m:26s} | 5-Fold CV: {cv_sc:.3f}% | Holdout: {ho_sc:.3f}% | HO (cal): {ho_cal:.3f}%")

    # Full Ensemble Progression Comparison
    prev = dict(np.load(CACHE_DIR / "holdout_verification_4paradigm.npz"))
    prev_models = [
        "TabICLv2_clean_log", "CatBoost_Optuna_V4", "LGBM_Optuna_V4",
        "XGB_Optuna_V4", "LGBM_Optuna_DAE", "CB_Optuna_DAE", "PyTorch_ResNet_Huber",
    ]
    prev_oof = {m: prev["P_oof"][:, i] for i, m in enumerate(prev_models)}
    prev_ho = {m: prev["P_hold"][:, i] for i, m in enumerate(prev_models)}

    lk = dict(np.load(CACHE_DIR / "holdout_verification_linear_kernel.npz"))

    def eval_ens(label, names, oof_map, ho_map):
        P_d = np.column_stack([oof_map[n] for n in names])
        P_h = np.column_stack([ho_map[n] for n in names])
        nest = np.zeros(len(y_dev))
        for tr_i, va_i in folds:
            w, c = fit_geometric_simplex_mape(P_d[tr_i], y_dev[tr_i])
            nest[va_i] = predict_geometric_blend(P_d[va_i], w, c)
        w, c = fit_geometric_simplex_mape(P_d, y_dev)
        ho = mape(y_ho, predict_geometric_blend(P_h, w, c))
        print(f"{label:48s} | Nested CV: {mape(y_dev, nest):.3f}% | Holdout: {ho:.3f}%")
        return w, c

    all_oof = {**prev_oof, **{m: lk[f"oof_{m}"] for m in ["KRR_Composite_MKL", "SVR_Composite_MKL", "Ridge_Full_Text_Inter"]}, **oof}
    all_ho = {**prev_ho, **{m: lk[f"ho_{m}"] for m in ["KRR_Composite_MKL", "SVR_Composite_MKL", "Ridge_Full_Text_Inter"]}, **ho_preds}

    print("\n================ ENSEMBLE PROGRESSION (NESTED 5-FOLD CV vs LOCKED HOLDOUT) ================")
    eval_ens("1. Original 4-Paradigm Ensemble", prev_models, all_oof, all_ho)
    eval_ens("2. 5-Paradigm Ensemble (MKL v1)", prev_models + ["KRR_Composite_MKL", "SVR_Composite_MKL"], all_oof, all_ho)
    eval_ens("3. Pure MKL v2 Kernel Ensemble (Zero DL/Trees!)", MKL_V2_MODELS, all_oof, all_ho)
    names_v2 = prev_models + MKL_V2_MODELS
    w_v2, c_v2 = eval_ens("4. 5-Paradigm Ensemble (MKL v2 + Clean MKL)", names_v2, all_oof, all_ho)

    print(f"\nLearned 5-Paradigm MKL v2 Weights (c = {c_v2:.5f}):")
    for name, wt in sorted(zip(names_v2, w_v2), key=lambda x: -x[1]):
        if wt >= 0.001:
            print(f"  {name:28s}: {wt * 100:6.2f}%")

    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
