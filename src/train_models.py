"""Step 3: Train 11 fast, diverse, MAPE-aligned models on cached RichFeatureBuilderV2 5-fold CV of dev_df.

Key mathematical alignment:
- Predicting z = (price / area) / 100_000 has O(1) scale (~1.5), and MAPE(z_hat, z) == MAPE(price_hat, price)!
- Predicting log(price / area) with L1/Huber/RMSE gives smooth multiplicative diversity.
- holdout_df (15%) and submission_df (appartments_test.csv) are NOT touched here.
"""
import pickle
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from lightgbm import LGBMRegressor, early_stopping
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v2.pkl"
PPM2_SCALE = 100_000.0


def main():
    t0 = time.time()
    labeled_df = load_labeled_data()
    dev_df, _ = make_dev_holdout_split(labeled_df)
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)
    print(f"Loaded cached 5-fold features in {time.time() - t0:.1f}s", flush=True)

    model_names = [
        "CatBoost_log_MAE",
        "CatBoost_ppm2_MAPE",
        "CatBoost_log_RMSE",
        "LGBM_log_L1",
        "LGBM_ppm2_MAPE",
        "LGBM_log_Huber",
        "XGB_log_L1",
        "XGB_exact_MAPE",
        "HistGB_log_L1",
        "Linear_Ridge_QT",
        "MLP_Quantile",
        "ExtraTrees_log",
    ]
    oof = {m: np.zeros(len(dev_df)) for m in model_names}

    cb_common = dict(
        iterations=1800,
        learning_rate=0.035,
        depth=6,
        l2_leaf_reg=5.0,
        verbose=0,
        allow_writing_files=False,
    )

    for fold_idx, fc in enumerate(cached_folds):
        ft = time.time()
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        X_tr = fc["X_tr_num"]
        X_va = fc["X_va_num"]

        y_tr_raw = y_dev[tr_idx]
        y_va_raw = y_dev[va_idx]
        area_tr = area_dev[tr_idx]
        area_va = area_dev[va_idx]

        # Target 1: log(price / area)
        y_tr_log = np.log(y_tr_raw / area_tr)
        y_va_log = np.log(y_va_raw / area_va)
        y_log_mean = float(np.mean(y_tr_log))

        # Target 2: scaled ppm2 = (price / area) / 100_000 -> O(1) scale, exact MAPE invariance!
        z_tr = (y_tr_raw / area_tr) / PPM2_SCALE
        z_va = (y_va_raw / area_va) / PPM2_SCALE

        # 1. CatBoost log(ppm2) MAE
        cb_mae = CatBoostRegressor(loss_function="MAE", random_seed=RANDOM_STATE + fold_idx, **cb_common)
        cb_mae.fit(X_tr, y_tr_log, eval_set=(X_va, y_va_log), early_stopping_rounds=120, verbose=False)
        oof["CatBoost_log_MAE"][va_idx] = np.exp(cb_mae.predict(X_va)) * area_va

        # 2. CatBoost scaled ppm2 direct MAPE
        cb_mape = CatBoostRegressor(loss_function="MAPE", random_seed=RANDOM_STATE + 100 + fold_idx, **cb_common)
        cb_mape.fit(X_tr, z_tr, eval_set=(X_va, z_va), early_stopping_rounds=120, verbose=False)
        oof["CatBoost_ppm2_MAPE"][va_idx] = cb_mape.predict(X_va) * PPM2_SCALE * area_va

        # 3. CatBoost log(ppm2) RMSE
        cb_rmse = CatBoostRegressor(loss_function="RMSE", random_seed=RANDOM_STATE + 200 + fold_idx, **cb_common)
        cb_rmse.fit(X_tr, y_tr_log, eval_set=(X_va, y_va_log), early_stopping_rounds=120, verbose=False)
        oof["CatBoost_log_RMSE"][va_idx] = np.exp(cb_rmse.predict(X_va)) * area_va

        # 4. LightGBM log(ppm2) L1
        lgbm_l1 = LGBMRegressor(
            objective="regression_l1", n_estimators=2000, learning_rate=0.025,
            num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=3.0,
            random_state=RANDOM_STATE + fold_idx, verbose=-1, n_jobs=-1,
        )
        lgbm_l1.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], callbacks=[early_stopping(100, verbose=False)])
        oof["LGBM_log_L1"][va_idx] = np.exp(lgbm_l1.predict(X_va)) * area_va

        # 5. LightGBM scaled ppm2 direct MAPE
        lgbm_mape = LGBMRegressor(
            objective="mape", n_estimators=2000, learning_rate=0.025,
            num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=3.0,
            random_state=RANDOM_STATE + 100 + fold_idx, verbose=-1, n_jobs=-1,
        )
        lgbm_mape.fit(X_tr, z_tr, eval_set=[(X_va, z_va)], callbacks=[early_stopping(100, verbose=False)])
        oof["LGBM_ppm2_MAPE"][va_idx] = lgbm_mape.predict(X_va) * PPM2_SCALE * area_va

        # 6. LightGBM log(ppm2) Huber
        lgbm_hub = LGBMRegressor(
            objective="huber", alpha=0.15, n_estimators=2000, learning_rate=0.025,
            num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=3.0,
            random_state=RANDOM_STATE + 200 + fold_idx, verbose=-1, n_jobs=-1,
        )
        lgbm_hub.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], callbacks=[early_stopping(100, verbose=False)])
        oof["LGBM_log_Huber"][va_idx] = np.exp(lgbm_hub.predict(X_va)) * area_va

        # 7. XGBoost log(ppm2) L1
        xgb_l1 = XGBRegressor(
            objective="reg:absoluteerror", eval_metric="mae",
            n_estimators=2000, learning_rate=0.025, max_depth=5, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=3.0,
            early_stopping_rounds=100, random_state=RANDOM_STATE + fold_idx, n_jobs=-1,
        )
        xgb_l1.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], verbose=False)
        oof["XGB_log_L1"][va_idx] = np.exp(xgb_l1.predict(X_va)) * area_va

        # 8. XGBoost exact MAPE (L1 on scaled ppm2 with sample_weight = 1/z)
        xgb_mape = XGBRegressor(
            objective="reg:absoluteerror", eval_metric="mape",
            n_estimators=2000, learning_rate=0.025, max_depth=5, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=3.0,
            early_stopping_rounds=100, random_state=RANDOM_STATE + 100 + fold_idx, n_jobs=-1,
        )
        w_tr = 1.0 / z_tr
        w_tr = w_tr / np.mean(w_tr)
        xgb_mape.fit(X_tr, z_tr, sample_weight=w_tr, eval_set=[(X_va, z_va)], verbose=False)
        oof["XGB_exact_MAPE"][va_idx] = xgb_mape.predict(X_va) * PPM2_SCALE * area_va

        X_tr_clean = X_tr.fillna(0.0).replace([np.inf, -np.inf], 0.0)
        X_va_clean = X_va.fillna(0.0).replace([np.inf, -np.inf], 0.0)

        # 9. sklearn HistGradientBoostingRegressor L1 (different histogram splitting implementation)
        hgb = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=800, learning_rate=0.03, max_leaf_nodes=31,
            min_samples_leaf=20, l2_regularization=3.0, early_stopping=True,
            validation_fraction=0.12, n_iter_no_change=30, random_state=RANDOM_STATE + fold_idx,
        )
        hgb.fit(X_tr_clean, y_tr_log)
        oof["HistGB_log_L1"][va_idx] = np.exp(hgb.predict(X_va_clean)) * area_va

        # 10. Linear Ridge on QuantileTransformed features (centered target!)
        lin_ridge = Pipeline([
            ("qt", QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=RANDOM_STATE + fold_idx)),
            ("model", Ridge(alpha=200.0)),
        ])
        lin_ridge.fit(X_tr_clean, y_tr_log - y_log_mean)
        oof["Linear_Ridge_QT"][va_idx] = np.exp(lin_ridge.predict(X_va_clean) + y_log_mean) * area_va

        # 11. Fast Neural Net (MLP on centered target)
        mlp_pipe = Pipeline([
            ("qt", QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=RANDOM_STATE + fold_idx)),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(64, 32), activation="relu", alpha=3.0,
                learning_rate_init=2e-3, max_iter=120, early_stopping=True,
                validation_fraction=0.15, n_iter_no_change=12, random_state=RANDOM_STATE + fold_idx,
            )),
        ])
        mlp_pipe.fit(X_tr_clean, y_tr_log - y_log_mean)
        oof["MLP_Quantile"][va_idx] = np.exp(mlp_pipe.predict(X_va_clean) + y_log_mean) * area_va

        # 12. ExtraTrees
        et = ExtraTreesRegressor(
            n_estimators=250, max_features=0.45, min_samples_leaf=2,
            random_state=RANDOM_STATE + fold_idx, n_jobs=-1,
        )
        et.fit(X_tr_clean, y_tr_log)
        oof["ExtraTrees_log"][va_idx] = np.exp(et.predict(X_va_clean)) * area_va

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"CB_MAE: {mape(y_va_raw, oof['CatBoost_log_MAE'][va_idx]):.3f}% | "
            f"CB_MAPE: {mape(y_va_raw, oof['CatBoost_ppm2_MAPE'][va_idx]):.3f}% | "
            f"LGBM_L1: {mape(y_va_raw, oof['LGBM_log_L1'][va_idx]):.3f}% | "
            f"LGBM_MAPE: {mape(y_va_raw, oof['LGBM_ppm2_MAPE'][va_idx]):.3f}% | "
            f"XGB_MAPE: {mape(y_va_raw, oof['XGB_exact_MAPE'][va_idx]):.3f}% | "
            f"Ridge: {mape(y_va_raw, oof['Linear_Ridge_QT'][va_idx]):.3f}%",
            flush=True,
        )

    print(f"\n=== 5-Fold OOF MAPE Leaderboard on dev_df (total {time.time() - t0:.1f}s) ===", flush=True)
    scores = [(m, mape(y_dev, oof[m])) for m in model_names]
    scores.sort(key=lambda x: x[1])
    for m, sc in scores:
        print(f"  {m:22s}: {sc:.3f}%")

    np.savez(CACHE_DIR / "oof_preds_dev.npz", y_dev=y_dev, **oof)
    print(f"\nSaved OOF predictions to {CACHE_DIR / 'oof_preds_dev.npz'}")

    best_name = scores[0][0]
    err_pct = np.abs(y_dev - oof[best_name]) / y_dev * 100.0
    err_df = dev_df[["id", "layout", "area", "ownership", "condition", "price"]].copy()
    err_df["pred"] = oof[best_name].round(0)
    err_df["err_%"] = err_pct.round(1)
    err_df["text_snip"] = dev_df["text"].str.replace(r"\s+", " ", regex=True).str.slice(0, 100)
    print(f"\n=== Top 10 worst OOF errors ({best_name}) ===")
    print(err_df.nlargest(10, "err_%").to_string(index=False))


if __name__ == "__main__":
    main()
