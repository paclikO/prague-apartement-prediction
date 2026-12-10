"""Step 4: Optimize & evaluate ensemble strategies directly for MAPE using nested 5-fold CV on dev_df."""
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import QuantileRegressor

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def fit_simplex_mape_weights(P: np.ndarray, y: np.ndarray, log_space: bool = False) -> tuple[np.ndarray, float]:
    """Find non-negative weights (summing to 1) + scalar multiplier c minimizing MAPE."""
    n_models = P.shape[1]
    logP = np.log(np.maximum(P, 1.0))

    def loss_fn(params):
        raw_w = params[:n_models]
        # Softmax for smooth simplex optimization
        e_w = np.exp(raw_w - np.max(raw_w))
        w = e_w / np.sum(e_w)
        c = params[n_models]
        if log_space:
            pred = c * np.exp(logP @ w)
        else:
            pred = c * (P @ w)
        return mape(y, pred)

    # Start from uniform weights + c=1.0
    x0 = np.zeros(n_models + 1)
    x0[-1] = 1.0
    res = minimize(loss_fn, x0, method="Powell", options={"maxiter": 5000, "ftol": 1e-6})
    raw_w = res.x[:n_models]
    e_w = np.exp(raw_w - np.max(raw_w))
    w = e_w / np.sum(e_w)
    c = float(res.x[n_models])
    return w, c


def predict_blend(P: np.ndarray, w: np.ndarray, c: float, log_space: bool = False) -> np.ndarray:
    if log_space:
        return c * np.exp(np.log(np.maximum(P, 1.0)) @ w)
    return c * (P @ w)


def main():
    for fname in ["oof_preds_dev_with_tabicl.npz", "oof_preds_dev_all20.npz", "oof_preds_dev.npz"]:
        npz_path = CACHE_DIR / fname
        if npz_path.exists():
            break
    print(f"Loading OOF archive: {npz_path.name}")
    data = np.load(npz_path)
    y_dev = data["y_dev"]
    raw_names = [k for k in data.files if k != "y_dev"]
    model_names = [
        m for m in raw_names
        if np.all(np.isfinite(data[m])) and mape(y_dev, data[m]) < 15.0
    ]
    P = np.column_stack([data[m] for m in model_names])

    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    folds = make_cv_folds(dev_df)

    print("=== Single-Model 5-Fold OOF MAPE ===")
    for i, m in enumerate(model_names):
        print(f"  {m:22s}: {mape(y_dev, P[:, i]):.3f}%")

    # 1. Equal average of all 12 models
    print(f"\nEqual average (all 12):         {mape(y_dev, P.mean(axis=1)):.3f}%")

    # 2. Equal average of top 6 models
    order = np.argsort([mape(y_dev, P[:, i]) for i in range(len(model_names))])
    top6_idx = order[:6]
    print(f"Equal average (top 6):          {mape(y_dev, P[:, top6_idx].mean(axis=1)):.3f}%")

    # 3. Nested 5-fold CV for Linear Simplex Blend (arithmetic)
    oof_arith = np.zeros(len(y_dev))
    oof_geom = np.zeros(len(y_dev))
    oof_l1_meta = np.zeros(len(y_dev))

    weights_geom_list = []
    c_geom_list = []

    for tr_idx, va_idx in folds:
        # Arithmetic blend
        w_a, c_a = fit_simplex_mape_weights(P[tr_idx], y_dev[tr_idx], log_space=False)
        oof_arith[va_idx] = predict_blend(P[va_idx], w_a, c_a, log_space=False)

        # Geometric (log-space) blend
        w_g, c_g = fit_simplex_mape_weights(P[tr_idx], y_dev[tr_idx], log_space=True)
        oof_geom[va_idx] = predict_blend(P[va_idx], w_g, c_g, log_space=True)
        weights_geom_list.append(w_g)
        c_geom_list.append(c_g)

        # L1 QuantileRegressor meta-learner on log(P)
        qr = QuantileRegressor(quantile=0.5, alpha=0.005, solver="highs")
        qr.fit(np.log(np.maximum(P[tr_idx], 1.0)), np.log(y_dev[tr_idx]))
        oof_l1_meta[va_idx] = np.exp(qr.predict(np.log(np.maximum(P[va_idx], 1.0))))

    print(f"\n=== Nested 5-Fold CV Ensemble MAPE (strictly out-of-fold!) ===")
    print(f"  Arithmetic Simplex Blend:     {mape(y_dev, oof_arith):.3f}%")
    print(f"  Geometric Simplex Blend:      {mape(y_dev, oof_geom):.3f}%")
    print(f"  L1 Quantile Meta-Stacker:     {mape(y_dev, oof_l1_meta):.3f}%")

    # Full-dev optimal weights (for inspection & saving)
    w_full, c_full = fit_simplex_mape_weights(P, y_dev, log_space=True)
    print(f"\n=== Learned Geometric Ensemble Weights (c = {c_full:.5f}) ===")
    for m, w in sorted(zip(model_names, w_full), key=lambda x: -x[1]):
        if w >= 0.005:
            print(f"  {m:22s}: {w:.4f}")

    # Correlation matrix of top models' log-residuals
    best_idx = order[0]
    print("\n=== Error Diversity (corr of % errors with best model CatBoost_log_RMSE) ===")
    e_best = (P[:, best_idx] - y_dev) / y_dev
    for i in order:
        e_i = (P[:, i] - y_dev) / y_dev
        corr = np.corrcoef(e_best, e_i)[0, 1]
        print(f"  {model_names[i]:22s}: corr={corr:.3f} | MAPE={mape(y_dev, P[:, i]):.3f}%")


if __name__ == "__main__":
    main()
