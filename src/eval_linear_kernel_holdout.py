"""Stage 4: Strict Zero-Leakage Locked Holdout Verification (750 untouched rows)
for all 14 tuned OLS / L1 / L2 / ElasticNet / Huber / KernelRidge / SVR / Composite MKL models,
plus full side-by-side comparison and 5-Paradigm Ensemble integration check against
cache/holdout_verification_4paradigm.npz.
"""
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    HuberRegressor,
)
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
from linear_features import (
    LinearKernelFeatureBuilder,
    compute_feature_weights,
    select_collinearity_pruned_cols,
    weighted_laplacian_kernel,
    weighted_rbf_kernel,
    weighted_matern32_kernel,
)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
EARTH_RADIUS_KM = 6371.0

LINEAR_MODELS = [
    "OLS_Raw_V4",
    "OLS_Engineered_Pruned",
    "OLS_PostLasso",
    "Ridge_Engineered_Inter",
    "Ridge_Full_Text_Inter",
    "Lasso_Engineered_Inter",
    "ElasticNet_Eng_Inter",
    "Huber_Eng_Inter",
]

KERNEL_MODELS = [
    "KRR_WeightedRBF",
    "KRR_WeightedPoly2",
    "KRR_WeightedMatern32",
    "KRR_WeightedLaplacian",
    "SVR_WeightedLaplacian",
    "KRR_Composite_MKL",
    "SVR_Composite_MKL",
]

ALL_MODELS = LINEAR_MODELS + KERNEL_MODELS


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

    corpus_dev = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values
    corpus_ho = (holdout_df["address"].fillna("") + " " + holdout_df["text"].fillna("")).values

    with open(CACHE_DIR / "best_linear_params.json") as f:
        lp = json.load(f)
    with open(CACHE_DIR / "best_kernel_params.json") as f:
        kp = json.load(f)

    oof = {m: np.zeros(len(dev_df)) for m in ALL_MODELS}
    ho_log_sum = {m: np.zeros(len(holdout_df)) for m in ALL_MODELS}

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ft = time.time()
        fold_train = dev_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = dev_df.iloc[va_idx].reset_index(drop=True)

        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean
        area_va = area_dev[va_idx]

        # 1. Fit RichFeatureBuilderV2 strictly on fold_train
        fb_v4 = RichFeatureBuilderV2(random_state=RANDOM_STATE + fold_idx)
        X_tr_num, X_tr_cat = fb_v4.fit_transform_train(fold_train, fold_train["price"])
        X_va_num, X_va_cat = fb_v4.transform(fold_val)
        X_ho_num, X_ho_cat = fb_v4.transform(holdout_df)

        # 2. Build Linear & Kernel Feature Views strictly on fold_train
        fb_base = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=False, use_splines=False, use_spatial_rbf=False,
            use_domain_inter=False, poly_top_k=0, random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_base = fb_base.fit_transform(X_tr_num, X_tr_cat, y_tr_log)
        X_va_base = fb_base.transform(X_va_num, X_va_cat)
        X_ho_base = fb_base.transform(X_ho_num, X_ho_cat)

        fb_ohe = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=20, use_splines=False,
            use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_ohe = fb_ohe.fit_transform(X_tr_num, X_tr_cat, y_tr_log)
        X_va_ohe = fb_ohe.transform(X_va_num, X_va_cat)
        X_ho_ohe = fb_ohe.transform(X_ho_num, X_ho_cat)

        fb_med = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=20, use_splines=True,
            spline_knots=5, spline_degree=2, use_spatial_rbf=True, n_spatial_knots=25,
            use_domain_inter=True, poly_top_k=0, random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_med = fb_med.fit_transform(X_tr_num, X_tr_cat, y_tr_log)
        X_va_med = fb_med.transform(X_va_num, X_va_cat)
        X_ho_med = fb_med.transform(X_ho_num, X_ho_cat)

        fb_rich = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=15, use_splines=True,
            spline_knots=6, spline_degree=2, use_spatial_rbf=True, n_spatial_knots=30,
            use_domain_inter=True, poly_top_k=35, random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_rich = fb_rich.fit_transform(X_tr_num, X_tr_cat, y_tr_log)
        X_va_rich = fb_rich.transform(X_va_num, X_va_cat)
        X_ho_rich = fb_rich.transform(X_ho_num, X_ho_cat)

        # TF-IDF strictly on fold_train
        wvec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        W_tr = wvec.fit_transform(corpus_dev[tr_idx])
        W_va = wvec.transform(corpus_dev[va_idx])
        W_ho = wvec.transform(corpus_ho)

        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=20000, min_df=5, sublinear_tf=True)
        C_tr = cvec.fit_transform(corpus_dev[tr_idx])
        C_va = cvec.transform(corpus_dev[va_idx])
        C_ho = cvec.transform(corpus_ho)

        TF_tr = hstack([W_tr, C_tr]).tocsr()
        TF_va = hstack([W_va, C_va]).tocsr()
        TF_ho = hstack([W_ho, C_ho]).tocsr()

        def record(name, p_va_c, p_ho_c):
            p_va_log = np.clip(p_va_c + y_mean, 9.5, 13.5)
            p_ho_log = np.clip(p_ho_c + y_mean, 9.5, 13.5)
            oof[name][va_idx] = np.exp(p_va_log) * area_va
            ho_log_sum[name] += p_ho_log

        # ---- EXPLICIT LINEAR MODELS ----
        # 0. OLS_Raw_V4 (reference uncurated OLS)
        m_ols_raw = LinearRegression().fit(X_tr_base, y_tr_c)
        record("OLS_Raw_V4", m_ols_raw.predict(X_va_base), m_ols_raw.predict(X_ho_base))

        # 1. OLS_Engineered_Pruned
        p = lp["OLS_Engineered_Pruned"]
        Xtr_o, Xva_o, Xho_o = (X_tr_med, X_va_med, X_ho_med) if p["view"] == "med" else (X_tr_rich, X_va_rich, X_ho_rich)
        sel = select_collinearity_pruned_cols(Xtr_o, y_tr_c, max_corr=p["max_corr"], top_k=p["top_k"])
        m_olsp = LinearRegression().fit(Xtr_o[:, sel], y_tr_c)
        record("OLS_Engineered_Pruned", m_olsp.predict(Xva_o[:, sel]), m_olsp.predict(Xho_o[:, sel]))

        # 2. OLS_PostLasso
        p = lp["OLS_PostLasso"]
        las_scr = Lasso(alpha=p["lasso_alpha"], max_iter=4000).fit(X_tr_rich, y_tr_c)
        active = np.where(np.abs(las_scr.coef_) > 1e-6)[0]
        order = active[np.argsort(np.abs(las_scr.coef_[active]))[::-1]]
        sel_pl = []
        for idx in order:
            if not sel_pl:
                sel_pl.append(int(idx))
                continue
            if np.max(np.abs(X_tr_rich[:, sel_pl].T @ X_tr_rich[:, idx]) / len(X_tr_rich)) < p["max_corr"]:
                sel_pl.append(int(idx))
        m_pl = LinearRegression().fit(X_tr_rich[:, sel_pl], y_tr_c)
        record("OLS_PostLasso", m_pl.predict(X_va_rich[:, sel_pl]), m_pl.predict(X_ho_rich[:, sel_pl]))

        # 3. Ridge_Engineered_Inter
        m_r = Ridge(alpha=lp["Ridge_Engineered_Inter"]["alpha"]).fit(X_tr_rich, y_tr_c)
        record("Ridge_Engineered_Inter", m_r.predict(X_va_rich), m_r.predict(X_ho_rich))

        # 4. Ridge_Full_Text_Inter
        p = lp["Ridge_Full_Text_Inter"]
        Xtr_rt = hstack([csr_matrix(X_tr_rich * p["tab_scale"]), TF_tr]).tocsr()
        Xva_rt = hstack([csr_matrix(X_va_rich * p["tab_scale"]), TF_va]).tocsr()
        Xho_rt = hstack([csr_matrix(X_ho_rich * p["tab_scale"]), TF_ho]).tocsr()
        m_rt = Ridge(alpha=p["alpha"]).fit(Xtr_rt, y_tr_c)
        record("Ridge_Full_Text_Inter", m_rt.predict(Xva_rt), m_rt.predict(Xho_rt))

        # 5. Lasso_Engineered_Inter
        m_l = Lasso(alpha=lp["Lasso_Engineered_Inter"]["alpha"], max_iter=5000).fit(X_tr_rich, y_tr_c)
        record("Lasso_Engineered_Inter", m_l.predict(X_va_rich), m_l.predict(X_ho_rich))

        # 6. ElasticNet_Eng_Inter
        p = lp["ElasticNet_Eng_Inter"]
        m_en = ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=5000).fit(X_tr_rich, y_tr_c)
        record("ElasticNet_Eng_Inter", m_en.predict(X_va_rich), m_en.predict(X_ho_rich))

        # 7. Huber_Eng_Inter
        p = lp["Huber_Eng_Inter"]
        m_hub = HuberRegressor(alpha=p["alpha"], epsilon=p["epsilon"], max_iter=1000).fit(X_tr_rich, y_tr_c)
        record("Huber_Eng_Inter", m_hub.predict(X_va_rich), m_hub.predict(X_ho_rich))

        # ---- KERNEL REGRESSION MODELS ----
        # 8. KRR_WeightedRBF
        p = kp["KRR_WeightedRBF"]
        w = compute_feature_weights(X_tr_base, y_tr_c, method=p["method"], power=p["power"], floor=p["floor"], alpha=150.0)
        g = p["gamma_mult"] / X_tr_base.shape[1]
        m = KernelRidge(alpha=p["alpha"], kernel="precomputed").fit(weighted_rbf_kernel(X_tr_base, X_tr_base, w, g), y_tr_c)
        record("KRR_WeightedRBF", m.predict(weighted_rbf_kernel(X_va_base, X_tr_base, w, g)), m.predict(weighted_rbf_kernel(X_ho_base, X_tr_base, w, g)))

        # 9. KRR_WeightedPoly2
        p = kp["KRR_WeightedPoly2"]
        w = compute_feature_weights(X_tr_base, y_tr_c, method="ridge_corr", power=p["power"], floor=p["floor"], alpha=150.0)
        sqw = np.sqrt(w)[None, :]
        X1, X2, X3 = X_tr_base * sqw, X_va_base * sqw, X_ho_base * sqw
        g = p["gamma_mult"] / X_tr_base.shape[1]
        m = KernelRidge(alpha=p["alpha"], kernel="precomputed").fit((g * (X1 @ X1.T) + p["coef0"]) ** 2, y_tr_c)
        record("KRR_WeightedPoly2", m.predict((g * (X2 @ X1.T) + p["coef0"]) ** 2), m.predict((g * (X3 @ X1.T) + p["coef0"]) ** 2))

        # 10. KRR_WeightedMatern32
        p = kp["KRR_WeightedMatern32"]
        w = compute_feature_weights(X_tr_base, y_tr_c, method="ridge_corr", power=p["power"], floor=p["floor"], alpha=150.0)
        ls = p["ls_mult"] * np.sqrt(X_tr_base.shape[1])
        m = KernelRidge(alpha=p["alpha"], kernel="precomputed").fit(weighted_matern32_kernel(X_tr_base, X_tr_base, w, ls), y_tr_c)
        record("KRR_WeightedMatern32", m.predict(weighted_matern32_kernel(X_va_base, X_tr_base, w, ls)), m.predict(weighted_matern32_kernel(X_ho_base, X_tr_base, w, ls)))

        # 11. KRR_WeightedLaplacian
        p_lap = kp["KRR_WeightedLaplacian"]
        Xtr_l = X_tr_ohe if p_lap["use_ohe"] else X_tr_base
        Xva_l = X_va_ohe if p_lap["use_ohe"] else X_va_base
        Xho_l = X_ho_ohe if p_lap["use_ohe"] else X_ho_base
        w_lap = compute_feature_weights(Xtr_l, y_tr_c, method=p_lap["method"], power=p_lap["power"], floor=p_lap["floor"], alpha=150.0)
        D_wlap_tr = cdist(Xtr_l * w_lap[None, :], Xtr_l * w_lap[None, :], metric="cityblock") / Xtr_l.shape[1]
        D_wlap_va = cdist(Xva_l * w_lap[None, :], Xtr_l * w_lap[None, :], metric="cityblock") / Xtr_l.shape[1]
        D_wlap_ho = cdist(Xho_l * w_lap[None, :], Xtr_l * w_lap[None, :], metric="cityblock") / Xtr_l.shape[1]
        m = KernelRidge(alpha=p_lap["alpha"], kernel="precomputed").fit(np.exp(-p_lap["gamma_mult"] * D_wlap_tr), y_tr_c)
        record("KRR_WeightedLaplacian", m.predict(np.exp(-p_lap["gamma_mult"] * D_wlap_va)), m.predict(np.exp(-p_lap["gamma_mult"] * D_wlap_ho)))

        # 12. SVR_WeightedLaplacian
        p = kp["SVR_WeightedLaplacian"]
        w_s = compute_feature_weights(X_tr_base, y_tr_c, method=p["method"], power=p["power"], floor=p["floor"], alpha=150.0)
        g = p["gamma_mult"] / X_tr_base.shape[1]
        m = SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"]).fit(weighted_laplacian_kernel(X_tr_base, X_tr_base, w_s, g), y_tr_c)
        record("SVR_WeightedLaplacian", m.predict(weighted_laplacian_kernel(X_va_base, X_tr_base, w_s, g)), m.predict(weighted_laplacian_kernel(X_ho_base, X_tr_base, w_s, g)))

        # Precompute Geo + TF-IDF Cosine + Linear kernels for Composite MKL
        c_tr = np.radians(X_tr_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_va = np.radians(X_va_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_ho = np.radians(X_ho_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        D_geo_tr = haversine_distances(c_tr, c_tr) * EARTH_RADIUS_KM
        D_geo_va = haversine_distances(c_va, c_tr) * EARTH_RADIUS_KM
        D_geo_ho = haversine_distances(c_ho, c_tr) * EARTH_RADIUS_KM

        K_txt_tr = 0.6 * (W_tr @ W_tr.T).toarray() + 0.4 * (C_tr @ C_tr.T).toarray()
        K_txt_va = 0.6 * (W_va @ W_tr.T).toarray() + 0.4 * (C_va @ C_tr.T).toarray()
        K_txt_ho = 0.6 * (W_ho @ W_tr.T).toarray() + 0.4 * (C_ho @ C_tr.T).toarray()

        K_lin_tr = (X_tr_base @ X_tr_base.T) / X_tr_base.shape[1]
        K_lin_va = (X_va_base @ X_tr_base.T) / X_tr_base.shape[1]
        K_lin_ho = (X_ho_base @ X_tr_base.T) / X_tr_base.shape[1]

        def make_mkl(pm):
            Ktr = np.exp(-pm["gamma_lap"] * D_wlap_tr) + pm["w_geo"] * np.exp(-pm["gamma_geo"] * D_geo_tr) + pm["w_txt"] * K_txt_tr + pm["w_lin"] * K_lin_tr
            Kva = np.exp(-pm["gamma_lap"] * D_wlap_va) + pm["w_geo"] * np.exp(-pm["gamma_geo"] * D_geo_va) + pm["w_txt"] * K_txt_va + pm["w_lin"] * K_lin_va
            Kho = np.exp(-pm["gamma_lap"] * D_wlap_ho) + pm["w_geo"] * np.exp(-pm["gamma_geo"] * D_geo_ho) + pm["w_txt"] * K_txt_ho + pm["w_lin"] * K_lin_ho
            return Ktr, Kva, Kho

        # 13. KRR_Composite_MKL
        p = kp["KRR_Composite_MKL"]
        Ktr, Kva, Kho = make_mkl(p)
        m = KernelRidge(alpha=p["alpha"], kernel="precomputed").fit(Ktr, y_tr_c)
        record("KRR_Composite_MKL", m.predict(Kva), m.predict(Kho))

        # 14. SVR_Composite_MKL
        p = kp["SVR_Composite_MKL"]
        Ktr, Kva, Kho = make_mkl(p)
        m = SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"]).fit(Ktr, y_tr_c)
        record("SVR_Composite_MKL", m.predict(Kva), m.predict(Kho))

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"PostLassoOLS: {mape(y_dev[va_idx], oof['OLS_PostLasso'][va_idx]):.3f}% | "
            f"RidgeTxt: {mape(y_dev[va_idx], oof['Ridge_Full_Text_Inter'][va_idx]):.3f}% | "
            f"KRR_MKL: {mape(y_dev[va_idx], oof['KRR_Composite_MKL'][va_idx]):.3f}% | "
            f"SVR_MKL: {mape(y_dev[va_idx], oof['SVR_Composite_MKL'][va_idx]):.3f}%",
            flush=True,
        )

    ho_preds = {m: np.exp(ho_log_sum[m] / 5.0) * area_ho for m in ALL_MODELS}

    # Save linear/kernel holdout predictions
    np.savez(
        CACHE_DIR / "holdout_verification_linear_kernel.npz",
        **{f"oof_{m}": oof[m] for m in ALL_MODELS},
        **{f"ho_{m}": ho_preds[m] for m in ALL_MODELS},
    )

    # Load existing 4-paradigm benchmark (GBDTs, DAE, ResNet, TabICLv2)
    prev = dict(np.load(CACHE_DIR / "holdout_verification_4paradigm.npz"))
    prev_models = [k[4:] for k in prev.keys() if k.startswith("oof_")]

    print(f"\n================ FULL LEADERBOARD (5-FOLD CV vs LOCKED HOLDOUT) ================")
    print(f"{'Model':28s} | {'Paradigm':16s} | {'5-Fold CV':>10s} | {'Holdout':>10s} | {'HO (cal)':>10s}")
    print("-" * 86)

    rows = []
    for m in ALL_MODELS:
        fam = "Kernel (MKL)" if "MKL" in m else ("Kernel" if m.startswith(("KRR_", "SVR_")) else "Linear/OLS")
        cv_sc = mape(y_dev, oof[m])
        ho_sc = mape(y_ho, ho_preds[m])
        # Learn 1-parameter multiplicative calibration c strictly on dev_df OOF
        res_c = minimize(lambda c: mape(y_dev, c[0] * oof[m]), [0.99], method="Nelder-Mead")
        ho_cal = mape(y_ho, float(res_c.x[0]) * ho_preds[m])
        rows.append((m, fam, cv_sc, ho_sc, ho_cal))

    for m in prev_models:
        fam = (
            "ICL Transformer" if "TabICL" in m else
            "Deep Learning" if "ResNet" in m else
            "DAE -> GBDT" if "DAE" in m else "GBDT"
        )
        cv_sc = mape(y_dev, prev[f"oof_{m}"])
        ho_sc = mape(y_ho, prev[f"ho_{m}"])
        res_c = minimize(lambda c: mape(y_dev, c[0] * prev[f"oof_{m}"]), [0.99], method="Nelder-Mead")
        ho_cal = mape(y_ho, float(res_c.x[0]) * prev[f"ho_{m}"])
        rows.append((m, fam, cv_sc, ho_sc, ho_cal))

    for m, fam, cv_sc, ho_sc, ho_cal in sorted(rows, key=lambda r: r[2]):
        print(f"{m:28s} | {fam:16s} | {cv_sc:9.3f}% | {ho_sc:9.3f}% | {ho_cal:9.3f}%")

    # Error correlation analysis (relative errors on dev_df)
    print("\n================ ERROR CORRELATION WITH EXISTING PARADIGMS (dev_df) ================")
    check_new = ["SVR_Composite_MKL", "KRR_Composite_MKL", "KRR_WeightedLaplacian", "Ridge_Full_Text_Inter", "Huber_Eng_Inter", "OLS_PostLasso"]
    check_old = ["TabICLv2_clean_log", "LGBM_Optuna_V4", "CatBoost_Optuna_V4", "PyTorch_ResNet_Huber"]
    err_new = {m: (oof[m] - y_dev) / y_dev for m in check_new}
    err_old = {m: (prev[f"oof_{m}"] - y_dev) / y_dev for m in check_old}
    header = f"{'New Model':24s} | " + " | ".join(f"{o[:12]:>12s}" for o in check_old)
    print(header)
    print("-" * len(header))
    for nm in check_new:
        corrs = [np.corrcoef(err_new[nm], err_old[om])[0, 1] for om in check_old]
        print(f"{nm:24s} | " + " | ".join(f"{c:12.3f}" for c in corrs))

    # 5-Paradigm Ensemble Check (Nested 5-fold CV on dev_df + 1-shot Holdout)
    print("\n================ ENSEMBLE INTEGRATION CHECK ================")
    # Existing 4-paradigm ensemble
    P_dev_4 = np.column_stack([prev[f"oof_{m}"] for m in prev_models])
    P_ho_4 = np.column_stack([prev[f"ho_{m}"] for m in prev_models])
    nest_4 = np.zeros(len(y_dev))
    for tr_i, va_i in folds:
        w, c = fit_geometric_simplex_mape(P_dev_4[tr_i], y_dev[tr_i])
        nest_4[va_i] = predict_geometric_blend(P_dev_4[va_i], w, c)
    w4, c4 = fit_geometric_simplex_mape(P_dev_4, y_dev)
    ho_4 = mape(y_ho, predict_geometric_blend(P_ho_4, w4, c4))
    print(f"Existing 4-Paradigm Ensemble          | Nested CV: {mape(y_dev, nest_4):.3f}% | Holdout: {ho_4:.3f}%")

    # Pure Linear + Kernel Ensemble (Zero Trees, Zero Deep Learning, Zero Transformers!)
    lk_subset = ["SVR_Composite_MKL", "KRR_Composite_MKL", "KRR_WeightedLaplacian", "Ridge_Full_Text_Inter", "Huber_Eng_Inter"]
    P_dev_lk = np.column_stack([oof[m] for m in lk_subset])
    P_ho_lk = np.column_stack([ho_preds[m] for m in lk_subset])
    nest_lk = np.zeros(len(y_dev))
    for tr_i, va_i in folds:
        w, c = fit_geometric_simplex_mape(P_dev_lk[tr_i], y_dev[tr_i])
        nest_lk[va_i] = predict_geometric_blend(P_dev_lk[va_i], w, c)
    wlk, clk = fit_geometric_simplex_mape(P_dev_lk, y_dev)
    ho_lk = mape(y_ho, predict_geometric_blend(P_ho_lk, wlk, clk))
    print(f"Pure Linear+Kernel Ensemble (No DL!)  | Nested CV: {mape(y_dev, nest_lk):.3f}% | Holdout: {ho_lk:.3f}%")

    # 5-Paradigm Ensemble (Existing 4 + Top Kernel/Linear)
    add_models = ["SVR_Composite_MKL", "KRR_Composite_MKL", "Ridge_Full_Text_Inter", "Huber_Eng_Inter"]
    all_ens_names = prev_models + add_models
    P_dev_5 = np.column_stack([prev[f"oof_{m}"] for m in prev_models] + [oof[m] for m in add_models])
    P_ho_5 = np.column_stack([prev[f"ho_{m}"] for m in prev_models] + [ho_preds[m] for m in add_models])
    nest_5 = np.zeros(len(y_dev))
    for tr_i, va_i in folds:
        w, c = fit_geometric_simplex_mape(P_dev_5[tr_i], y_dev[tr_i])
        nest_5[va_i] = predict_geometric_blend(P_dev_5[va_i], w, c)
    w5, c5 = fit_geometric_simplex_mape(P_dev_5, y_dev)
    ho_5 = mape(y_ho, predict_geometric_blend(P_ho_5, w5, c5))
    print(f"New 5-Paradigm Ensemble (+Kernel/Lin) | Nested CV: {mape(y_dev, nest_5):.3f}% | Holdout: {ho_5:.3f}%")
    print("\nLearned 5-Paradigm Weights (c = {:.5f}):".format(c5))
    for name, wt in sorted(zip(all_ens_names, w5), key=lambda x: -x[1]):
        if wt >= 0.001:
            print(f"  {name:28s}: {wt * 100:6.2f}%")

    print(f"\nTotal holdout verification time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
