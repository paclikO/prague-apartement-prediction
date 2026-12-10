"""Stage 1: Baseline & Preprocessing Ablation for OLS, L1 (Lasso), L2 (Ridge),
ElasticNet, Huber, KernelRidge, and SVR on cached V4 5-fold CV (dev_df only).
"""
import pickle
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    HuberRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
    QuantileTransformer,
    PowerTransformer,
)
from sklearn.feature_selection import VarianceThreshold

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v4.pkl"


def clean_matrix(df: pd.DataFrame) -> np.ndarray:
    arr = df.values.astype(np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr


def impute_and_scale(X_tr_raw: np.ndarray, X_va_raw: np.ndarray, mode: str, seed: int):
    # Median imputation strictly on X_tr
    med = np.nanmedian(X_tr_raw, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr = np.where(np.isnan(X_tr_raw), med, X_tr_raw)
    X_va = np.where(np.isnan(X_va_raw), med, X_va_raw)

    # Drop zero-variance columns
    vt = VarianceThreshold(threshold=1e-10)
    X_tr = vt.fit_transform(X_tr)
    X_va = vt.transform(X_va)

    if mode == "standard":
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_va = sc.transform(X_va)
    elif mode == "standard_clip5":
        sc = StandardScaler()
        X_tr = np.clip(sc.fit_transform(X_tr), -5.0, 5.0)
        X_va = np.clip(sc.transform(X_va), -5.0, 5.0)
    elif mode == "robust_clip8":
        sc = RobustScaler()
        X_tr = np.clip(sc.fit_transform(X_tr), -8.0, 8.0)
        X_va = np.clip(sc.transform(X_va), -8.0, 8.0)
    elif mode == "winsor_standard":
        # Clip extreme 0.5% / 99.5% tails on continuous features before standardizing
        lo = np.percentile(X_tr, 0.5, axis=0)
        hi = np.percentile(X_tr, 99.5, axis=0)
        # Only clip columns with >2 unique values (don't crush rare binary flags!)
        n_uniq = np.array([len(np.unique(X_tr[:, j])) for j in range(X_tr.shape[1])])
        cont_mask = n_uniq > 2
        X_tr_w = X_tr.copy()
        X_va_w = X_va.copy()
        X_tr_w[:, cont_mask] = np.clip(X_tr_w[:, cont_mask], lo[cont_mask], hi[cont_mask])
        X_va_w[:, cont_mask] = np.clip(X_va_w[:, cont_mask], lo[cont_mask], hi[cont_mask])
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr_w)
        X_va = sc.transform(X_va_w)
    elif mode == "quantile_normal":
        qt = QuantileTransformer(
            n_quantiles=500, output_distribution="normal", random_state=seed
        )
        X_tr = np.clip(qt.fit_transform(X_tr), -5.0, 5.0)
        X_va = np.clip(qt.transform(X_va), -5.0, 5.0)
    else:
        raise ValueError(mode)
    return X_tr, X_va


def eval_models_on_scaler(cached_folds, y_dev, area_dev, mode: str, models_fn):
    oof = {}
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        X_tr_raw = clean_matrix(fc["X_tr_num"])
        X_va_raw = clean_matrix(fc["X_va_num"])
        X_tr, X_va = impute_and_scale(X_tr_raw, X_va_raw, mode, RANDOM_STATE + fold_idx)

        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean
        area_va = area_dev[va_idx]

        for name, mdl in models_fn():
            if name not in oof:
                oof[name] = np.zeros(len(y_dev))
            mdl.fit(X_tr, y_tr_c)
            pred_log = mdl.predict(X_va) + y_mean
            pred_log = np.clip(pred_log, 9.5, 13.5)
            oof[name][va_idx] = np.exp(pred_log) * area_va
    return {k: mape(y_dev, v) for k, v in oof.items()}


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)

    print("=== 1. Scaler Ablation (Ridge alpha=100, Huber alpha=10, SVR RBF C=0.5) ===")
    for mode in ["standard", "standard_clip5", "winsor_standard", "robust_clip8", "quantile_normal"]:
        mt = time.time()
        res = eval_models_on_scaler(
            cached_folds,
            y_dev,
            area_dev,
            mode,
            lambda: [
                ("Ridge_a100", Ridge(alpha=100.0)),
                ("Huber_a10", HuberRegressor(alpha=10.0, epsilon=1.25, max_iter=500)),
                ("SVR_RBF", SVR(kernel="rbf", C=0.5, epsilon=0.01)),
            ],
        )
        print(
            f"  {mode:18s} ({time.time() - mt:4.1f}s) | "
            + " | ".join(f"{k}: {v:.3f}%" for k, v in res.items()),
            flush=True,
        )

    print("\n=== 2. Full Baseline Family Sweep on V4 (winsor_standard) ===")
    mt = time.time()
    res_all = eval_models_on_scaler(
        cached_folds,
        y_dev,
        area_dev,
        "winsor_standard",
        lambda: [
            ("OLS_raw_V4", LinearRegression()),
            ("Ridge_a10", Ridge(alpha=10.0)),
            ("Ridge_a100", Ridge(alpha=100.0)),
            ("Ridge_a500", Ridge(alpha=500.0)),
            ("Lasso_a1e-3", Lasso(alpha=1e-3, max_iter=5000)),
            ("Lasso_a3e-3", Lasso(alpha=3e-3, max_iter=5000)),
            ("ElasticNet_1e-3", ElasticNet(alpha=1e-3, l1_ratio=0.5, max_iter=5000)),
            ("ElasticNet_3e-3", ElasticNet(alpha=3e-3, l1_ratio=0.3, max_iter=5000)),
            ("Huber_a10_e1.2", HuberRegressor(alpha=10.0, epsilon=1.2, max_iter=500)),
            ("Huber_a50_e1.2", HuberRegressor(alpha=50.0, epsilon=1.2, max_iter=500)),
            ("KRR_RBF_a0.3", KernelRidge(alpha=0.3, kernel="rbf", gamma=1.0 / 208)),
            ("KRR_Lap_a0.3", KernelRidge(alpha=0.3, kernel="laplacian", gamma=1.0 / 208)),
            ("KRR_Poly2_a10", KernelRidge(alpha=10.0, kernel="poly", degree=2, coef0=1.0)),
            ("SVR_RBF_C0.5", SVR(kernel="rbf", C=0.5, epsilon=0.01)),
            ("SVR_RBF_C1.0", SVR(kernel="rbf", C=1.0, epsilon=0.01)),
            ("SVR_Poly2_C0.2", SVR(kernel="poly", degree=2, C=0.2, coef0=1.0, epsilon=0.01)),
        ],
    )
    for k, v in sorted(res_all.items(), key=lambda x: x[1]):
        print(f"  {k:20s}: {v:.3f}%")
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
