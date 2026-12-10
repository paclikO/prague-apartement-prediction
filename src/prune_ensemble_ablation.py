"""Fast pruning ablation: compare full 7-8 model All-E5 ensemble against compact Top-2/3/4/5 subsets
on Nested 5-Fold CV (dev_df) and Locked Holdout (750 rows).
"""
from pathlib import Path
import numpy as np

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE
from pipeline import fit_geometric_simplex_mape, predict_geometric_blend

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def main():
    dev_df, holdout_df = make_dev_holdout_split(load_labeled_data())
    folds = make_cv_folds(dev_df, n_splits=5, random_state=RANDOM_STATE)
    y_dev, y_ho = dev_df["price"].values, holdout_df["price"].values

    prev = dict(np.load(CACHE_DIR / "holdout_verification_4paradigm.npz"))
    prev_names = [
        "TabICLv2_clean_log", "CatBoost_Optuna_V4", "LGBM_Optuna_V4",
        "XGB_Optuna_V4", "LGBM_Optuna_DAE", "CB_Optuna_DAE", "PyTorch_ResNet_Huber",
    ]
    mkl2 = dict(np.load(CACHE_DIR / "holdout_verification_mkl_v2.npz"))
    e5 = dict(np.load(CACHE_DIR / "holdout_verification_e5.npz"))
    e5_gt = dict(np.load(CACHE_DIR / "holdout_verification_e5_gbdt_tabicl.npz"))

    oof = {
        **{m: prev["P_oof"][:, i] for i, m in enumerate(prev_names)},
        "KRR_MKL_v2_ARD": mkl2["oof_KRR_MKL_v2_ARD"],
        "SVR_MKL_v3_E5": e5["oof_SVR_MKL_v3_E5"],
        "HuberKRR_MKL_v3_E5": e5["oof_HuberKRR_MKL_v3_E5"],
        "PyTorch_DualTower_E5": e5["oof_PyTorch_DualTower_E5"],
        "LGBM_Optuna_V5_E5": e5_gt["oof_LGBM_Optuna_V5_E5"],
        "CatBoost_Optuna_V5_E5": e5_gt["oof_CatBoost_Optuna_V5_E5"],
        "TabICLv2_clean_E5": e5_gt["oof_TabICLv2_clean_E5"],
    }
    ho = {
        **{m: prev["P_hold"][:, i] for i, m in enumerate(prev_names)},
        "KRR_MKL_v2_ARD": mkl2["ho_KRR_MKL_v2_ARD"],
        "SVR_MKL_v3_E5": e5["ho_SVR_MKL_v3_E5"],
        "HuberKRR_MKL_v3_E5": e5["ho_HuberKRR_MKL_v3_E5"],
        "PyTorch_DualTower_E5": e5["ho_PyTorch_DualTower_E5"],
        "LGBM_Optuna_V5_E5": e5_gt["ho_LGBM_Optuna_V5_E5"],
        "CatBoost_Optuna_V5_E5": e5_gt["ho_CatBoost_Optuna_V5_E5"],
        "TabICLv2_clean_E5": e5_gt["ho_TabICLv2_clean_E5"],
    }

    subsets = [
        ("Top-2 (SVR_MKL_v3_E5 + TabICL_E5)", ["SVR_MKL_v3_E5", "TabICLv2_clean_E5"]),
        ("Top-3 (SVR_E5 + TabICL_E5 + DualTower_E5)", ["SVR_MKL_v3_E5", "TabICLv2_clean_E5", "PyTorch_DualTower_E5"]),
        ("Top-4 (+ TabICL_log)", ["SVR_MKL_v3_E5", "TabICLv2_clean_E5", "TabICLv2_clean_log", "PyTorch_DualTower_E5"]),
        ("Top-4 (+ HuberKRR_E5, 1 TabICL)", ["SVR_MKL_v3_E5", "HuberKRR_MKL_v3_E5", "TabICLv2_clean_E5", "PyTorch_DualTower_E5"]),
        ("Top-4 (+ LGBM_E5, 4 pure paradigms)", ["SVR_MKL_v3_E5", "TabICLv2_clean_E5", "PyTorch_DualTower_E5", "LGBM_Optuna_V5_E5"]),
        ("Top-5 (SVR_E5 + HuberKRR_E5 + TabICL_E5 + DualTower + LGBM_E5)", ["SVR_MKL_v3_E5", "HuberKRR_MKL_v3_E5", "TabICLv2_clean_E5", "PyTorch_DualTower_E5", "LGBM_Optuna_V5_E5"]),
        ("Top-5 (SVR_E5 + KRR_v2 + TabICL_E5 + TabICL_log + DualTower)", ["SVR_MKL_v3_E5", "KRR_MKL_v2_ARD", "TabICLv2_clean_E5", "TabICLv2_clean_log", "PyTorch_DualTower_E5"]),
        ("Full-7 (All non-zero models)", ["SVR_MKL_v3_E5", "KRR_MKL_v2_ARD", "HuberKRR_MKL_v3_E5", "TabICLv2_clean_E5", "TabICLv2_clean_log", "PyTorch_DualTower_E5", "LGBM_Optuna_V5_E5"]),
    ]

    print(f"{'Subset':64s} | {'Nested CV':>9s} | {'Holdout':>8s} | Weights")
    print("-" * 125)
    for label, names in subsets:
        P_d = np.column_stack([oof[n] for n in names])
        P_h = np.column_stack([ho[n] for n in names])
        nest = np.zeros(len(y_dev))
        for tr_i, va_i in folds:
            w, c = fit_geometric_simplex_mape(P_d[tr_i], y_dev[tr_i])
            nest[va_i] = predict_geometric_blend(P_d[va_i], w, c)
        w, c = fit_geometric_simplex_mape(P_d, y_dev)
        ho_sc = mape(y_ho, predict_geometric_blend(P_h, w, c))
        w_str = ", ".join(f"{n.split('_')[0]}:{wt*100:.0f}%" for n, wt in zip(names, w) if wt >= 0.01)
        print(f"{label:64s} | {mape(y_dev, nest):8.3f}% | {ho_sc:7.3f}% | {w_str}")


if __name__ == "__main__":
    main()
