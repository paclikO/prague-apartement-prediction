"""V4 Experiment: Empirically-parametrized continuous features + Optuna tuning (LGBM, XGB, CatBoost)
+ V4 TabICLv2_clean_log on 5-fold CV of dev_df (holdout_df remains untouched!).

Directly benchmarks against V3 nested 5-fold CV MAPE (8.186%).
"""
import inspect
import json
import pickle
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import optuna
from lightgbm import LGBMRegressor, early_stopping
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from tabicl import TabICLRegressor

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE
from features import RichFeatureBuilderV2
from pipeline import (
    TABICL_EXCLUDE_PREFIXES,
    TABICL_CATS,
    make_tabicl,
    fit_geometric_simplex_mape,
    predict_geometric_blend,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)
FOLD_CACHE_V4 = CACHE_DIR / "dev_folds_v4.pkl"


def get_or_build_v4_folds(dev_df: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]):
    if FOLD_CACHE_V4.exists():
        t0 = time.time()
        with open(FOLD_CACHE_V4, "rb") as f:
            cached = pickle.load(f)
        print(f"Loaded cached V4 5-fold features in {time.time() - t0:.1f}s", flush=True)
        return cached

    t0 = time.time()
    cached = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ft = time.time()
        fold_train = dev_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = dev_df.iloc[va_idx].reset_index(drop=True)
        fb = RichFeatureBuilderV2(random_state=RANDOM_STATE + fold_idx)
        X_tr_num, X_tr_cat = fb.fit_transform_train(fold_train, fold_train["price"])
        X_va_num, X_va_cat = fb.transform(fold_val)
        cached.append({
            "tr_idx": tr_idx,
            "va_idx": va_idx,
            "X_tr_num": X_tr_num.astype(np.float32),
            "X_tr_cat": X_tr_cat,
            "X_va_num": X_va_num.astype(np.float32),
            "X_va_cat": X_va_cat,
        })
        print(f"  Built V4 fold {fold_idx + 1}/5 ({X_tr_num.shape[1]} num) in {time.time() - ft:.1f}s", flush=True)

    with open(FOLD_CACHE_V4, "wb") as f:
        pickle.dump(cached, f)
    print(f"Saved V4 fold cache (total {time.time() - t0:.1f}s)", flush=True)
    return cached


def eval_lgbm(params: dict, cached_folds, y_dev, area_dev) -> tuple[float, np.ndarray]:
    oof = np.zeros(len(y_dev))
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_va_log = np.log(y_dev[va_idx] / area_dev[va_idx])
        model = LGBMRegressor(
            n_estimators=2200,
            subsample_freq=1,
            random_state=RANDOM_STATE + fold_idx,
            verbose=-1,
            n_jobs=-1,
            **params,
        )
        model.fit(
            fc["X_tr_num"], y_tr_log,
            eval_set=[(fc["X_va_num"], y_va_log)],
            callbacks=[early_stopping(80, verbose=False)],
        )
        oof[va_idx] = np.exp(model.predict(fc["X_va_num"])) * area_dev[va_idx]
    return mape(y_dev, oof), oof


def eval_xgb(params: dict, cached_folds, y_dev, area_dev) -> tuple[float, np.ndarray]:
    oof = np.zeros(len(y_dev))
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_va_log = np.log(y_dev[va_idx] / area_dev[va_idx])
        model = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            n_estimators=2200,
            early_stopping_rounds=80,
            random_state=RANDOM_STATE + fold_idx,
            n_jobs=-1,
            **params,
        )
        model.fit(fc["X_tr_num"], y_tr_log, eval_set=[(fc["X_va_num"], y_va_log)], verbose=False)
        oof[va_idx] = np.exp(model.predict(fc["X_va_num"])) * area_dev[va_idx]
    return mape(y_dev, oof), oof


def eval_catboost(params: dict, cached_folds, y_dev, area_dev) -> tuple[float, np.ndarray]:
    oof = np.zeros(len(y_dev))
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_va_log = np.log(y_dev[va_idx] / area_dev[va_idx])
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=2400,
            random_seed=RANDOM_STATE + fold_idx,
            verbose=0,
            allow_writing_files=False,
            **params,
        )
        model.fit(fc["X_tr_num"], y_tr_log, eval_set=(fc["X_va_num"], y_va_log), early_stopping_rounds=100, verbose=False)
        oof[va_idx] = np.exp(model.predict(fc["X_va_num"])) * area_dev[va_idx]
    return mape(y_dev, oof), oof


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    folds = make_cv_folds(dev_df)
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values

    cached_folds = get_or_build_v4_folds(dev_df, folds)

    # --- 1. Optuna for LightGBM (25 trials) ---
    ts = time.time()
    print("\n[1/4] Tuning LightGBM with Optuna (25 trials)...", flush=True)
    def lgbm_obj(trial):
        obj = trial.suggest_categorical("objective", ["huber", "regression"])
        p = {
            "objective": obj,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.05, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 48),
            "min_child_samples": trial.suggest_int("min_child_samples", 12, 50),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
        }
        if obj == "huber":
            p["alpha"] = trial.suggest_float("alpha", 0.08, 0.35)
        score, _ = eval_lgbm(p, cached_folds, y_dev, area_dev)
        return score

    study_lgbm = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_lgbm.optimize(lgbm_obj, n_trials=25)
    best_lgbm_params = study_lgbm.best_params
    lgbm_score, oof_lgbm_opt = eval_lgbm(best_lgbm_params, cached_folds, y_dev, area_dev)
    print(f"  Best LGBM_Optuna OOF MAPE: {lgbm_score:.3f}% ({time.time() - ts:.1f}s) | params: {best_lgbm_params}", flush=True)

    # Also fit a second complementary LGBM with the OTHER objective (Huber vs RMSE)
    alt_lgbm_params = dict(best_lgbm_params)
    if alt_lgbm_params["objective"] == "huber":
        alt_lgbm_params.pop("alpha", None)
        alt_lgbm_params["objective"] = "regression"
    else:
        alt_lgbm_params["objective"] = "huber"
        alt_lgbm_params["alpha"] = 0.15
    lgbm_alt_score, oof_lgbm_alt = eval_lgbm(alt_lgbm_params, cached_folds, y_dev, area_dev)
    print(f"  Alt  LGBM_V4     OOF MAPE: {lgbm_alt_score:.3f}%", flush=True)

    # --- 2. Optuna for XGBoost (20 trials) ---
    ts = time.time()
    print("\n[2/4] Tuning XGBoost with Optuna (20 trials)...", flush=True)
    def xgb_obj(trial):
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.05, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 25.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.35, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 0.05),
        }
        score, _ = eval_xgb(p, cached_folds, y_dev, area_dev)
        return score

    study_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_xgb.optimize(xgb_obj, n_trials=20)
    best_xgb_params = study_xgb.best_params
    xgb_score, oof_xgb_opt = eval_xgb(best_xgb_params, cached_folds, y_dev, area_dev)
    print(f"  Best XGB_Optuna  OOF MAPE: {xgb_score:.3f}% ({time.time() - ts:.1f}s) | params: {best_xgb_params}", flush=True)

    # --- 3. Optuna for CatBoost (15 trials) ---
    ts = time.time()
    print("\n[3/4] Tuning CatBoost with Optuna (15 trials)...", flush=True)
    def cb_obj(trial):
        p = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.06, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.2, 3.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.5),
            "rsm": trial.suggest_float("rsm", 0.5, 1.0),
        }
        score, _ = eval_catboost(p, cached_folds, y_dev, area_dev)
        return score

    study_cb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_cb.optimize(cb_obj, n_trials=15)
    best_cb_params = study_cb.best_params
    cb_score, oof_cb_opt = eval_catboost(best_cb_params, cached_folds, y_dev, area_dev)
    print(f"  Best CB_Optuna   OOF MAPE: {cb_score:.3f}% ({time.time() - ts:.1f}s) | params: {best_cb_params}", flush=True)

    # --- 4. V4 TabICLv2_clean_log (with 17 empirically-parametrized continuous features) ---
    ts = time.time()
    print("\n[4/4] Running V4 TabICLv2_clean_log (with parametrized continuous features)...", flush=True)
    oof_tabicl_v4 = np.zeros(len(y_dev))
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        X_tr_num, X_va_num = fc["X_tr_num"], fc["X_va_num"]
        X_tr_cat, X_va_cat = fc["X_tr_cat"], fc["X_va_cat"]
        clean_cols = [c for c in X_tr_num.columns if not any(c.startswith(p) for p in TABICL_EXCLUDE_PREFIXES)]
        X_tr_icl = pd.concat([X_tr_num[clean_cols].reset_index(drop=True), X_tr_cat[TABICL_CATS].reset_index(drop=True)], axis=1)
        X_va_icl = pd.concat([X_va_num[clean_cols].reset_index(drop=True), X_va_cat[TABICL_CATS].reset_index(drop=True)], axis=1)

        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        model = make_tabicl(RANDOM_STATE + 50 + fold_idx, n_estimators=8)
        model.fit(X_tr_icl, y_tr_log)
        oof_tabicl_v4[va_idx] = np.exp(model.predict(X_va_icl)) * area_dev[va_idx]
    tabicl_v4_score = mape(y_dev, oof_tabicl_v4)
    print(f"  V4 TabICLv2_clean OOF MAPE: {tabicl_v4_score:.3f}% ({time.time() - ts:.1f}s)", flush=True)

    # --- Nested 5-Fold Ensemble Evaluation on dev_df ---
    v4_models = {
        "TabICLv2_clean_V4": oof_tabicl_v4,
        "CB_Optuna_V4": oof_cb_opt,
        "LGBM_Optuna_V4": oof_lgbm_opt,
        "LGBM_Alt_V4": oof_lgbm_alt,
        "XGB_Optuna_V4": oof_xgb_opt,
    }
    names = list(v4_models.keys())
    P = np.column_stack([v4_models[m] for m in names])

    oof_nested = np.zeros(len(y_dev))
    for tr_idx, va_idx in folds:
        w_f, c_f = fit_geometric_simplex_mape(P[tr_idx], y_dev[tr_idx])
        oof_nested[va_idx] = predict_geometric_blend(P[va_idx], w_f, c_f)

    w_full, c_full = fit_geometric_simplex_mape(P, y_dev)
    nested_v4 = mape(y_dev, oof_nested)

    print(f"\n=== V4 + OPTUNA RESULTS ON dev_df (total {time.time() - t0:.1f}s) ===", flush=True)
    for m in names:
        print(f"  {m:22s}: {mape(y_dev, v4_models[m]):.3f}%")
    print(f"\n  V3 Benchmark Nested 5-Fold OOF MAPE : 8.186%")
    print(f"  V4 + Optuna  Nested 5-Fold OOF MAPE : {nested_v4:.3f}%  (delta: {nested_v4 - 8.186:+.3f}%)")
    print(f"  Weights (c = {c_full:.5f}):")
    for m, w in sorted(zip(names, w_full), key=lambda x: -x[1]):
        print(f"    {m:22s}: {w:.4f}")

    best_params_out = {
        "lgbm": best_lgbm_params,
        "lgbm_alt": alt_lgbm_params,
        "xgb": best_xgb_params,
        "catboost": best_cb_params,
        "v4_nested_oof_mape": round(nested_v4, 4),
        "v4_single_mapes": {m: round(mape(y_dev, v4_models[m]), 4) for m in names},
    }
    with open(CACHE_DIR / "best_optuna_params.json", "w") as f:
        json.dump(best_params_out, f, indent=2)
    np.savez(CACHE_DIR / "oof_preds_dev_v4.npz", y_dev=y_dev, **v4_models)
    print(f"Saved Optuna params and V4 OOF predictions to {CACHE_DIR}", flush=True)


if __name__ == "__main__":
    main()
