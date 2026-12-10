"""Compare all 15 engineered Linear/OLS/Kernel models against the 7 existing
GBDT/DAE/ResNet/TabICLv2 models on both 5-fold CV (dev_df) and Locked Holdout (750 rows),
plus compute error correlations and test the 5-Paradigm Ensemble!
"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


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
    dev_df, holdout_df = make_dev_holdout_split(load_labeled_data())
    folds = make_cv_folds(dev_df, n_splits=5, random_state=RANDOM_STATE)
    y_dev = dev_df["price"].values
    y_ho = holdout_df["price"].values

    lk = dict(np.load(CACHE_DIR / "holdout_verification_linear_kernel.npz"))
    prev = dict(np.load(CACHE_DIR / "holdout_verification_4paradigm.npz"))

    # 4-paradigm npz uses P_oof, P_hold matching MODEL_NAMES from pipeline.py
    prev_models = [
        "TabICLv2_clean_log",
        "CatBoost_Optuna_V4",
        "LGBM_Optuna_V4",
        "XGB_Optuna_V4",
        "LGBM_Optuna_DAE",
        "CB_Optuna_DAE",
        "PyTorch_ResNet_Huber",
    ]
    prev_oof = {m: prev["P_oof"][:, i] for i, m in enumerate(prev_models)}
    prev_ho = {m: prev["P_hold"][:, i] for i, m in enumerate(prev_models)}

    lk_models = [k[4:] for k in lk.keys() if k.startswith("oof_")]
    lk_oof = {m: lk[f"oof_{m}"] for m in lk_models}
    lk_ho = {m: lk[f"ho_{m}"] for m in lk_models}

    print(f"\n================ UNIFIED LEADERBOARD (ALL 22 MODELS: 5-FOLD CV vs LOCKED HOLDOUT) ================")
    print(f"{'Model':28s} | {'Paradigm':16s} | {'5-Fold CV':>10s} | {'Holdout':>10s} | {'HO (cal)':>10s}")
    print("-" * 86)

    rows = []
    for m in lk_models:
        fam = "Kernel (MKL)" if "MKL" in m else ("Kernel" if m.startswith(("KRR_", "SVR_")) else "Linear/OLS")
        cv_sc = mape(y_dev, lk_oof[m])
        ho_sc = mape(y_ho, lk_ho[m])
        res_c = minimize(lambda c: mape(y_dev, c[0] * lk_oof[m]), [0.99], method="Nelder-Mead")
        ho_cal = mape(y_ho, float(res_c.x[0]) * lk_ho[m])
        rows.append((m, fam, cv_sc, ho_sc, ho_cal))

    for m in prev_models:
        fam = (
            "ICL Transformer" if "TabICL" in m else
            "Deep Learning" if "ResNet" in m else
            "DAE -> GBDT" if "DAE" in m else "GBDT"
        )
        cv_sc = mape(y_dev, prev_oof[m])
        ho_sc = mape(y_ho, prev_ho[m])
        res_c = minimize(lambda c: mape(y_dev, c[0] * prev_oof[m]), [0.99], method="Nelder-Mead")
        ho_cal = mape(y_ho, float(res_c.x[0]) * prev_ho[m])
        rows.append((m, fam, cv_sc, ho_sc, ho_cal))

    for m, fam, cv_sc, ho_sc, ho_cal in sorted(rows, key=lambda r: r[2]):
        print(f"{m:28s} | {fam:16s} | {cv_sc:9.3f}% | {ho_sc:9.3f}% | {ho_cal:9.3f}%")

    # Error correlation analysis
    print("\n================ RELATIVE ERROR CORRELATION WITH EXISTING PARADIGMS (dev_df) ================")
    check_new = ["SVR_Composite_MKL", "KRR_Composite_MKL", "KRR_WeightedLaplacian", "Ridge_Full_Text_Inter", "Huber_Eng_Inter", "OLS_PostLasso"]
    check_old = [m for m in ["TabICLv2_clean_log", "LGBM_Optuna_V4", "CatBoost_Optuna_V4", "PyTorch_ResNet_Huber"] if m in prev_oof]
    err_new = {m: (lk_oof[m] - y_dev) / y_dev for m in check_new}
    err_old = {m: (prev_oof[m] - y_dev) / y_dev for m in check_old}
    header = f"{'New Model':24s} | " + " | ".join(f"{o[:14]:>14s}" for o in check_old)
    print(header)
    print("-" * len(header))
    for nm in check_new:
        corrs = [np.corrcoef(err_new[nm], err_old[om])[0, 1] for om in check_old]
        print(f"{nm:24s} | " + " | ".join(f"{c:14.3f}" for c in corrs))

    # Ensembles
    print("\n================ ENSEMBLE COMPARISON (NESTED 5-FOLD CV vs LOCKED HOLDOUT) ================")
    P_dev_4 = np.column_stack([prev_oof[m] for m in prev_models])
    P_ho_4 = np.column_stack([prev_ho[m] for m in prev_models])
    nest_4 = np.zeros(len(y_dev))
    for tr_i, va_i in folds:
        w, c = fit_geometric_simplex_mape(P_dev_4[tr_i], y_dev[tr_i])
        nest_4[va_i] = predict_geometric_blend(P_dev_4[va_i], w, c)
    w4, c4 = fit_geometric_simplex_mape(P_dev_4, y_dev)
    ho_4 = mape(y_ho, predict_geometric_blend(P_ho_4, w4, c4))
    print(f"1. Existing 4-Paradigm Ensemble (No Kernel/Lin) | Nested CV: {mape(y_dev, nest_4):.3f}% | Holdout: {ho_4:.3f}%")

    # Pure Linear + Kernel Ensemble (Zero Trees, Zero Deep Learning, Zero Transformers!)
    lk_subset = ["SVR_Composite_MKL", "KRR_Composite_MKL", "KRR_WeightedLaplacian", "Ridge_Full_Text_Inter", "Huber_Eng_Inter"]
    P_dev_lk = np.column_stack([lk_oof[m] for m in lk_subset])
    P_ho_lk = np.column_stack([lk_ho[m] for m in lk_subset])
    nest_lk = np.zeros(len(y_dev))
    for tr_i, va_i in folds:
        w, c = fit_geometric_simplex_mape(P_dev_lk[tr_i], y_dev[tr_i])
        nest_lk[va_i] = predict_geometric_blend(P_dev_lk[va_i], w, c)
    wlk, clk = fit_geometric_simplex_mape(P_dev_lk, y_dev)
    ho_lk = mape(y_ho, predict_geometric_blend(P_ho_lk, wlk, clk))
    print(f"2. Pure Linear+Kernel Ensemble (Zero DL/Trees!) | Nested CV: {mape(y_dev, nest_lk):.3f}% | Holdout: {ho_lk:.3f}%")

    # New 5-Paradigm Ensemble (Existing 4 + Top Kernel/Linear)
    add_models = ["SVR_Composite_MKL", "KRR_Composite_MKL", "KRR_WeightedLaplacian", "Ridge_Full_Text_Inter", "Huber_Eng_Inter"]
    all_ens_names = prev_models + add_models
    P_dev_5 = np.column_stack([prev_oof[m] for m in prev_models] + [lk_oof[m] for m in add_models])
    P_ho_5 = np.column_stack([prev_ho[m] for m in prev_models] + [lk_ho[m] for m in add_models])
    nest_5 = np.zeros(len(y_dev))
    for tr_i, va_i in folds:
        w, c = fit_geometric_simplex_mape(P_dev_5[tr_i], y_dev[tr_i])
        nest_5[va_i] = predict_geometric_blend(P_dev_5[va_i], w, c)
    w5, c5 = fit_geometric_simplex_mape(P_dev_5, y_dev)
    ho_5 = mape(y_ho, predict_geometric_blend(P_ho_5, w5, c5))
    print(f"3. New 5-Paradigm Ensemble (+Kernel & Linear)   | Nested CV: {mape(y_dev, nest_5):.3f}% | Holdout: {ho_5:.3f}%")

    print(f"\nLearned 5-Paradigm Weights (c = {c5:.5f}):")
    for name, wt in sorted(zip(all_ens_names, w5), key=lambda x: -x[1]):
        if wt >= 0.001:
            print(f"  {name:28s}: {wt * 100:6.2f}%")


if __name__ == "__main__":
    main()
