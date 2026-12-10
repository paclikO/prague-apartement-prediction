"""Controlled zero-leakage evaluation of frozen multilingual-e5-small embeddings + V5 text-area
features on:
  1. LGBM_Optuna_V5_E5     (V4 + V5 text-area + 5 inner-CV E5 meta + 12 E5 PCA)
  2. CatBoost_Optuna_V5_E5 (V4 + V5 text-area + 5 inner-CV E5 meta + 12 E5 PCA)
  3. TabICLv2_clean_E5     (Clean V3 deterministic + 7 native cats + V5 text-area + 12 unsupervised E5 PCA; ZERO meta-features!)

Evaluates on 5-fold CV (dev_df, 4,250 rows) AND locked holdout (750 untouched rows),
then checks the updated 5-Paradigm + E5 ensemble against our 7.935% CV / 7.635% Holdout record.
"""
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from lightgbm import LGBMRegressor, early_stopping
from catboost import CatBoostRegressor

from data import (
    load_labeled_data,
    make_dev_holdout_split,
    make_cv_folds,
    mape,
    RANDOM_STATE,
)
from features import RichFeatureBuilderV2
from pipeline import (
    TABICL_EXCLUDE_PREFIXES,
    V4_PARAM_COLS,
    TABICL_CATS,
    OPTUNA_LGBM_HUBER,
    OPTUNA_CB,
    make_tabicl,
    fit_geometric_simplex_mape,
    predict_geometric_blend,
)
from exp_mkl_v2 import extract_v5_text_area_features
from exp_e5_mkl_v3_and_resnet import load_embeddings_for_df, center_and_normalize
from eval_e5_holdout import build_e5_oof_features_3way

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
NEW_MODELS = ["LGBM_Optuna_V5_E5", "CatBoost_Optuna_V5_E5", "TabICLv2_clean_E5"]


def main():
    t0 = time.time()
    dev_df, holdout_df = make_dev_holdout_split(load_labeled_data())
    folds = make_cv_folds(dev_df, n_splits=5, random_state=RANDOM_STATE)

    y_dev, area_dev = dev_df["price"].values, dev_df["area"].values
    y_ho, area_ho = holdout_df["price"].values, holdout_df["area"].values

    v5_dev = extract_v5_text_area_features(dev_df)
    v5_ho = extract_v5_text_area_features(holdout_df)
    E_dev = load_embeddings_for_df(dev_df)
    E_ho = load_embeddings_for_df(holdout_df)

    oof = {m: np.zeros(len(dev_df)) for m in NEW_MODELS}
    ho_log_sum = {m: np.zeros(len(holdout_df)) for m in NEW_MODELS}

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ft = time.time()
        fold_train = dev_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = dev_df.iloc[va_idx].reset_index(drop=True)

        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_va_log = np.log(y_dev[va_idx] / area_dev[va_idx])
        area_va = area_dev[va_idx]

        # 1. Fit RichFeatureBuilderV2 strictly on fold_train
        fb = RichFeatureBuilderV2(random_state=RANDOM_STATE + fold_idx)
        X_tr_num, X_tr_cat = fb.fit_transform_train(fold_train, fold_train["price"])
        X_va_num, X_va_cat = fb.transform(fold_val)
        X_ho_num, X_ho_cat = fb.transform(holdout_df)

        # 2. Fold-centered E5 embeddings + unsupervised PCA-12 + inner-CV E5 meta
        E_tr, E_va, E_ho_c = center_and_normalize(E_dev[tr_idx], E_dev[va_idx], E_ho)
        pca = PCA(n_components=12, random_state=RANDOM_STATE + fold_idx)
        pca_cols = [f"e5_pca_{i}" for i in range(12)]
        P_tr = pd.DataFrame(pca.fit_transform(E_tr), columns=pca_cols)
        P_va = pd.DataFrame(pca.transform(E_va), columns=pca_cols)
        P_ho = pd.DataFrame(pca.transform(E_ho_c), columns=pca_cols)

        e5_tr_df, e5_va_df, e5_ho_df = build_e5_oof_features_3way(
            E_tr, y_tr_log, X_tr_num["knn_wmean_k15"].values,
            E_va, X_va_num["knn_wmean_k15"].values,
            E_ho_c, X_ho_num["knn_wmean_k15"].values,
            seed=RANDOM_STATE + fold_idx,
        )

        # GBDT feature matrix: V4 + V5 text-area + 5 E5 OOF/kNN + 12 E5 PCA
        X_tr_gbdt = pd.concat([X_tr_num.reset_index(drop=True), v5_dev.iloc[tr_idx].reset_index(drop=True), e5_tr_df, P_tr], axis=1).astype(np.float32)
        X_va_gbdt = pd.concat([X_va_num.reset_index(drop=True), v5_dev.iloc[va_idx].reset_index(drop=True), e5_va_df, P_va], axis=1).astype(np.float32)
        X_ho_gbdt = pd.concat([X_ho_num.reset_index(drop=True), v5_ho.reset_index(drop=True), e5_ho_df, P_ho], axis=1).astype(np.float32)

        # 1. LGBM_Optuna_V5_E5
        lgbm = LGBMRegressor(n_estimators=2500, random_state=RANDOM_STATE + fold_idx, verbose=-1, n_jobs=-1, **OPTUNA_LGBM_HUBER)
        lgbm.fit(X_tr_gbdt, y_tr_log, eval_set=[(X_va_gbdt, y_va_log)], callbacks=[early_stopping(100, verbose=False)])
        oof["LGBM_Optuna_V5_E5"][va_idx] = np.exp(lgbm.predict(X_va_gbdt)) * area_va
        ho_log_sum["LGBM_Optuna_V5_E5"] += lgbm.predict(X_ho_gbdt)

        # 2. CatBoost_Optuna_V5_E5
        cb = CatBoostRegressor(iterations=2500, random_seed=RANDOM_STATE + 200 + fold_idx, verbose=0, allow_writing_files=False, **OPTUNA_CB)
        cb.fit(X_tr_gbdt, y_tr_log, eval_set=(X_va_gbdt, y_va_log), early_stopping_rounds=120, verbose=False)
        oof["CatBoost_Optuna_V5_E5"][va_idx] = np.exp(cb.predict(X_va_gbdt)) * area_va
        ho_log_sum["CatBoost_Optuna_V5_E5"] += cb.predict(X_ho_gbdt)

        # 3. TabICLv2_clean_E5 (ZERO target-derived meta-features; ONLY clean V3 + V5 text-area + 12 unsupervised E5 PCA + 7 native cats!)
        clean_cols = [
            c for c in X_tr_num.columns
            if not any(c.startswith(p) for p in TABICL_EXCLUDE_PREFIXES) and c not in V4_PARAM_COLS
        ]
        X_tr_icl = pd.concat([
            X_tr_num[clean_cols].reset_index(drop=True).astype(np.float32),
            v5_dev.iloc[tr_idx].reset_index(drop=True).astype(np.float32),
            P_tr.astype(np.float32),
            X_tr_cat[TABICL_CATS].reset_index(drop=True),
        ], axis=1)
        X_va_icl = pd.concat([
            X_va_num[clean_cols].reset_index(drop=True).astype(np.float32),
            v5_dev.iloc[va_idx].reset_index(drop=True).astype(np.float32),
            P_va.astype(np.float32),
            X_va_cat[TABICL_CATS].reset_index(drop=True),
        ], axis=1)
        X_ho_icl = pd.concat([
            X_ho_num[clean_cols].reset_index(drop=True).astype(np.float32),
            v5_ho.reset_index(drop=True).astype(np.float32),
            P_ho.astype(np.float32),
            X_ho_cat[TABICL_CATS].reset_index(drop=True),
        ], axis=1)

        tabicl = make_tabicl(RANDOM_STATE + 50 + fold_idx, n_estimators=8)
        tabicl.fit(X_tr_icl, y_tr_log)
        oof["TabICLv2_clean_E5"][va_idx] = np.exp(tabicl.predict(X_va_icl)) * area_va
        ho_log_sum["TabICLv2_clean_E5"] += tabicl.predict(X_ho_icl)

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"LGBM_E5: {mape(y_dev[va_idx], oof['LGBM_Optuna_V5_E5'][va_idx]):.3f}% | "
            f"CB_E5: {mape(y_dev[va_idx], oof['CatBoost_Optuna_V5_E5'][va_idx]):.3f}% | "
            f"TabICL_E5: {mape(y_dev[va_idx], oof['TabICLv2_clean_E5'][va_idx]):.3f}%",
            flush=True,
        )

    ho_preds = {m: np.exp(ho_log_sum[m] / 5.0) * area_ho for m in NEW_MODELS}
    np.savez(
        CACHE_DIR / "holdout_verification_e5_gbdt_tabicl.npz",
        **{f"oof_{m}": oof[m] for m in NEW_MODELS},
        **{f"ho_{m}": ho_preds[m] for m in NEW_MODELS},
    )

    # Compare directly against non-E5 counterparts
    prev = dict(np.load(CACHE_DIR / "holdout_verification_4paradigm.npz"))
    prev_models = [
        "TabICLv2_clean_log", "CatBoost_Optuna_V4", "LGBM_Optuna_V4",
        "XGB_Optuna_V4", "LGBM_Optuna_DAE", "CB_Optuna_DAE", "PyTorch_ResNet_Huber",
    ]
    prev_oof = {m: prev["P_oof"][:, i] for i, m in enumerate(prev_models)}
    prev_ho = {m: prev["P_hold"][:, i] for i, m in enumerate(prev_models)}

    print("\n================ DIRECT E5 vs NON-E5 ABLATION (5-FOLD CV vs LOCKED HOLDOUT) ================")
    pairs = [
        ("LGBM_Optuna_V4", "LGBM_Optuna_V5_E5"),
        ("CatBoost_Optuna_V4", "CatBoost_Optuna_V5_E5"),
        ("TabICLv2_clean_log", "TabICLv2_clean_E5"),
    ]
    for old_m, new_m in pairs:
        o_cv, o_ho = mape(y_dev, prev_oof[old_m]), mape(y_ho, prev_ho[old_m])
        n_cv, n_ho = mape(y_dev, oof[new_m]), mape(y_ho, ho_preds[new_m])
        print(f"  {old_m:22s}: CV {o_cv:.3f}% | HO {o_ho:.3f}%")
        print(f"  {new_m:22s}: CV {n_cv:.3f}% ({n_cv - o_cv:+.3f}%) | HO {n_ho:.3f}% ({n_ho - o_ho:+.3f}%)\n")

    # Ensemble check
    mkl2 = dict(np.load(CACHE_DIR / "holdout_verification_mkl_v2.npz"))
    e5 = dict(np.load(CACHE_DIR / "holdout_verification_e5.npz"))

    all_oof = {
        **prev_oof,
        "KRR_MKL_v2_ARD": mkl2["oof_KRR_MKL_v2_ARD"],
        "SVR_MKL_v3_E5": e5["oof_SVR_MKL_v3_E5"],
        "HuberKRR_MKL_v3_E5": e5["oof_HuberKRR_MKL_v3_E5"],
        "PyTorch_DualTower_E5": e5["oof_PyTorch_DualTower_E5"],
        **oof,
    }
    all_ho = {
        **prev_ho,
        "KRR_MKL_v2_ARD": mkl2["ho_KRR_MKL_v2_ARD"],
        "SVR_MKL_v3_E5": e5["ho_SVR_MKL_v3_E5"],
        "HuberKRR_MKL_v3_E5": e5["ho_HuberKRR_MKL_v3_E5"],
        "PyTorch_DualTower_E5": e5["ho_PyTorch_DualTower_E5"],
        **ho_preds,
    }

    def eval_ens(label, names):
        P_d = np.column_stack([all_oof[n] for n in names])
        P_h = np.column_stack([all_ho[n] for n in names])
        nest = np.zeros(len(y_dev))
        for tr_i, va_i in folds:
            w, c = fit_geometric_simplex_mape(P_d[tr_i], y_dev[tr_i])
            nest[va_i] = predict_geometric_blend(P_d[va_i], w, c)
        w, c = fit_geometric_simplex_mape(P_d, y_dev)
        ho = mape(y_ho, predict_geometric_blend(P_h, w, c))
        print(f"{label:52s} | Nested CV: {mape(y_dev, nest):.3f}% | Holdout: {ho:.3f}%")
        return w, c

    print("================ ENSEMBLE CHECK (ALL-E5 5-PARADIGM) ================")
    prev_e5_names = ["TabICLv2_clean_log", "LGBM_Optuna_V4", "CatBoost_Optuna_V4", "PyTorch_ResNet_Huber", "PyTorch_DualTower_E5", "SVR_MKL_v3_E5", "HuberKRR_MKL_v3_E5", "KRR_MKL_v2_ARD"]
    eval_ens("1. Previous 5-Paradigm + E5 (MKL v3 + DualTower)", prev_e5_names)

    full_e5_names = [
        "TabICLv2_clean_log", "TabICLv2_clean_E5",
        "LGBM_Optuna_V5_E5", "CatBoost_Optuna_V5_E5",
        "PyTorch_DualTower_E5",
        "SVR_MKL_v3_E5", "HuberKRR_MKL_v3_E5", "KRR_MKL_v2_ARD",
    ]
    w_f, c_f = eval_ens("2. Full E5 5-Paradigm (+LGBM_E5, CB_E5, TabICL_E5)", full_e5_names)

    print(f"\nLearned Full E5 5-Paradigm Weights (c = {c_f:.5f}):")
    for name, wt in sorted(zip(full_e5_names, w_f), key=lambda x: -x[1]):
        if wt >= 0.001:
            print(f"  {name:28s}: {wt * 100:6.2f}%")

    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
