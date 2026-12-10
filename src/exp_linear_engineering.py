"""Stage 2: Systematic Feature Engineering Ablation for OLS, L1 (Lasso), L2 (Ridge),
ElasticNet, L1-loss Linear (LinearSVR), and Weighted/Composite Kernel Models on 5-fold CV.
"""
import pickle
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR, LinearSVR

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE
from linear_features import (
    LinearKernelFeatureBuilder,
    compute_feature_weights,
    select_collinearity_pruned_cols,
    weighted_laplacian_kernel,
    weighted_rbf_kernel,
    weighted_matern32_kernel,
)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v4.pkl"


def run_ablation_config(name: str, cfg: dict, cached_folds, y_dev, area_dev):
    t0 = time.time()
    models = [
        "OLS_pruned_k80",
        "Ridge_a300",
        "Lasso_a1.2e-3",
        "ElasticNet_2e-3",
        "LinearSVR_L1",
        "KRR_Lap_unif",
        "KRR_WLap_p0.6",
        "SVR_WLap_p0.6",
    ]
    oof = {m: np.zeros(len(y_dev)) for m in models}
    n_feats = 0

    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean
        area_va = area_dev[va_idx]

        fb = LinearKernelFeatureBuilder(random_state=RANDOM_STATE + fold_idx, **cfg)
        X_tr = fb.fit_transform(fc["X_tr_num"], fc["X_tr_cat"], y_tr_log)
        X_va = fb.transform(fc["X_va_num"], fc["X_va_cat"])
        n_feats = X_tr.shape[1]

        # 1. Curated OLS (collinearity-pruned top-80)
        sel = select_collinearity_pruned_cols(X_tr, y_tr_c, max_corr=0.92, top_k=80)
        ols = LinearRegression().fit(X_tr[:, sel], y_tr_c)
        oof["OLS_pruned_k80"][va_idx] = np.exp(np.clip(ols.predict(X_va[:, sel]) + y_mean, 9.5, 13.5)) * area_va

        # 2. Ridge (L2)
        ridge = Ridge(alpha=300.0).fit(X_tr, y_tr_c)
        oof["Ridge_a300"][va_idx] = np.exp(np.clip(ridge.predict(X_va) + y_mean, 9.5, 13.5)) * area_va

        # 3. Lasso (L1)
        las = Lasso(alpha=1.2e-3, max_iter=5000).fit(X_tr, y_tr_c)
        oof["Lasso_a1.2e-3"][va_idx] = np.exp(np.clip(las.predict(X_va) + y_mean, 9.5, 13.5)) * area_va

        # 4. ElasticNet (L1+L2)
        en = ElasticNet(alpha=2.0e-3, l1_ratio=0.4, max_iter=5000).fit(X_tr, y_tr_c)
        oof["ElasticNet_2e-3"][va_idx] = np.exp(np.clip(en.predict(X_va) + y_mean, 9.5, 13.5)) * area_va

        # 5. LinearSVR (L1 loss + L2 reg, directly aligned with MAPE!)
        lsvr = LinearSVR(C=0.015, epsilon=0.005, max_iter=4000, random_state=RANDOM_STATE + fold_idx).fit(X_tr, y_tr_c)
        oof["LinearSVR_L1"][va_idx] = np.exp(np.clip(lsvr.predict(X_va) + y_mean, 9.5, 13.5)) * area_va

        # 6. Uniform Laplacian KRR
        gamma_u = 1.0 / X_tr.shape[1]
        K_tr_u = weighted_laplacian_kernel(X_tr, X_tr, np.ones(X_tr.shape[1]), gamma_u)
        K_va_u = weighted_laplacian_kernel(X_va, X_tr, np.ones(X_tr.shape[1]), gamma_u)
        krr_u = KernelRidge(alpha=0.25, kernel="precomputed").fit(K_tr_u, y_tr_c)
        oof["KRR_Lap_unif"][va_idx] = np.exp(np.clip(krr_u.predict(K_va_u) + y_mean, 9.5, 13.5)) * area_va

        # 7 & 8. Feature-Weighted Laplacian KRR & SVR (L1-loss Kernel!)
        w = compute_feature_weights(X_tr, y_tr_c, method="ridge_corr", power=0.6, floor=0.08, alpha=200.0)
        K_tr_w = weighted_laplacian_kernel(X_tr, X_tr, w, gamma_u)
        K_va_w = weighted_laplacian_kernel(X_va, X_tr, w, gamma_u)

        krr_w = KernelRidge(alpha=0.25, kernel="precomputed").fit(K_tr_w, y_tr_c)
        oof["KRR_WLap_p0.6"][va_idx] = np.exp(np.clip(krr_w.predict(K_va_w) + y_mean, 9.5, 13.5)) * area_va

        svr_w = SVR(kernel="precomputed", C=0.6, epsilon=0.005).fit(K_tr_w, y_tr_c)
        oof["SVR_WLap_p0.6"][va_idx] = np.exp(np.clip(svr_w.predict(K_va_w) + y_mean, 9.5, 13.5)) * area_va

    scores = {m: mape(y_dev, oof[m]) for m in models}
    print(f"\n[{name}] ({n_feats} feats, {time.time() - t0:.1f}s)", flush=True)
    for m in models:
        print(f"  {m:18s}: {scores[m]:.3f}%", flush=True)
    return scores


def main():
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)

    configs = [
        (
            "A_V4_Base_Only",
            dict(use_ohe=False, use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0),
        ),
        (
            "B_+DomainInter",
            dict(use_ohe=False, use_splines=False, use_spatial_rbf=False, use_domain_inter=True, poly_top_k=0),
        ),
        (
            "C_+Splines+GeoRBF+OHE",
            dict(use_ohe=True, use_splines=True, use_spatial_rbf=True, use_domain_inter=True, poly_top_k=0),
        ),
        (
            "D_+Top25_PairwiseInter",
            dict(use_ohe=True, use_splines=True, use_spatial_rbf=True, use_domain_inter=True, poly_top_k=25),
        ),
    ]

    for name, cfg in configs:
        run_ablation_config(name, cfg, cached_folds, y_dev, area_dev)


if __name__ == "__main__":
    main()
