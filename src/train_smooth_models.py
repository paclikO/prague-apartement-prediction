"""Step 4a: Train fast, smooth second-order loss models + end-to-end Sparse TF-IDF + Tabular Ridge
on cached RichFeatureBuilderV2 folds (dev_df only) to boost ensemble accuracy & diversity.
"""
import pickle
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import QuantileTransformer
from lightgbm import LGBMRegressor, early_stopping
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v2.pkl"


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values
    corpus_all = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)

    new_models = [
        "XGB_log_RMSE",
        "XGB_log_PseudoHuber",
        "LGBM_log_RMSE",
        "LGBM_log_Huber_shallow",
        "CatBoost_log_RMSE_d5",
        "CatBoost_log_RMSE_d7",
        "CatBoost_log_Huber",
        "Ridge_Full_Text_Tab",
    ]
    oof = {m: np.zeros(len(dev_df)) for m in new_models}

    for fold_idx, fc in enumerate(cached_folds):
        ft = time.time()
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        X_tr = fc["X_tr_num"]
        X_va = fc["X_va_num"]

        y_tr_raw, y_va_raw = y_dev[tr_idx], y_dev[va_idx]
        area_tr, area_va = area_dev[tr_idx], area_dev[va_idx]
        y_tr_log = np.log(y_tr_raw / area_tr)
        y_va_log = np.log(y_va_raw / area_va)
        y_mean = float(np.mean(y_tr_log))

        # 1. XGBoost log(ppm2) RMSE
        xgb_rmse = XGBRegressor(
            objective="reg:squarederror", eval_metric="rmse",
            n_estimators=2000, learning_rate=0.02, max_depth=5, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=4.0,
            early_stopping_rounds=100, random_state=RANDOM_STATE + fold_idx, n_jobs=-1,
        )
        xgb_rmse.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], verbose=False)
        oof["XGB_log_RMSE"][va_idx] = np.exp(xgb_rmse.predict(X_va)) * area_va

        # 2. XGBoost log(ppm2) Pseudo-Huber
        xgb_ph = XGBRegressor(
            objective="reg:pseudohubererror", huber_slope=0.15, eval_metric="mae",
            n_estimators=2000, learning_rate=0.025, max_depth=5, min_child_weight=5,
            subsample=0.8, colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=4.0,
            early_stopping_rounds=100, random_state=RANDOM_STATE + 50 + fold_idx, n_jobs=-1,
        )
        xgb_ph.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], verbose=False)
        oof["XGB_log_PseudoHuber"][va_idx] = np.exp(xgb_ph.predict(X_va)) * area_va

        # 3. LightGBM log(ppm2) RMSE
        lgbm_rmse = LGBMRegressor(
            objective="regression", n_estimators=2000, learning_rate=0.02,
            num_leaves=24, min_child_samples=25, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_alpha=0.5, reg_lambda=4.0,
            random_state=RANDOM_STATE + fold_idx, verbose=-1, n_jobs=-1,
        )
        lgbm_rmse.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], callbacks=[early_stopping(100, verbose=False)])
        oof["LGBM_log_RMSE"][va_idx] = np.exp(lgbm_rmse.predict(X_va)) * area_va

        # 4. LightGBM log(ppm2) Huber (shallower / more regularized)
        lgbm_hs = LGBMRegressor(
            objective="huber", alpha=0.20, n_estimators=2000, learning_rate=0.02,
            num_leaves=20, min_child_samples=25, subsample=0.75, subsample_freq=1,
            colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=5.0,
            random_state=RANDOM_STATE + 300 + fold_idx, verbose=-1, n_jobs=-1,
        )
        lgbm_hs.fit(X_tr, y_tr_log, eval_set=[(X_va, y_va_log)], callbacks=[early_stopping(100, verbose=False)])
        oof["LGBM_log_Huber_shallow"][va_idx] = np.exp(lgbm_hs.predict(X_va)) * area_va

        # 5. CatBoost log(ppm2) RMSE depth=5
        cb_d5 = CatBoostRegressor(
            loss_function="RMSE", iterations=2200, learning_rate=0.03, depth=5,
            l2_leaf_reg=4.0, random_seed=RANDOM_STATE + 300 + fold_idx,
            verbose=0, allow_writing_files=False,
        )
        cb_d5.fit(X_tr, y_tr_log, eval_set=(X_va, y_va_log), early_stopping_rounds=120, verbose=False)
        oof["CatBoost_log_RMSE_d5"][va_idx] = np.exp(cb_d5.predict(X_va)) * area_va

        # 6. CatBoost log(ppm2) RMSE depth=7
        cb_d7 = CatBoostRegressor(
            loss_function="RMSE", iterations=2000, learning_rate=0.025, depth=7,
            l2_leaf_reg=8.0, random_seed=RANDOM_STATE + 400 + fold_idx,
            verbose=0, allow_writing_files=False,
        )
        cb_d7.fit(X_tr, y_tr_log, eval_set=(X_va, y_va_log), early_stopping_rounds=120, verbose=False)
        oof["CatBoost_log_RMSE_d7"][va_idx] = np.exp(cb_d7.predict(X_va)) * area_va

        # 7. CatBoost log(ppm2) Huber
        cb_hub = CatBoostRegressor(
            loss_function="Huber:delta=0.2", iterations=2200, learning_rate=0.03, depth=6,
            l2_leaf_reg=5.0, random_seed=RANDOM_STATE + 500 + fold_idx,
            verbose=0, allow_writing_files=False,
        )
        cb_hub.fit(X_tr, y_tr_log, eval_set=(X_va, y_va_log), early_stopping_rounds=120, verbose=False)
        oof["CatBoost_log_Huber"][va_idx] = np.exp(cb_hub.predict(X_va)) * area_va

        # 8. End-to-end Ridge on [QuantileTransformed Tabular + Word+Char TF-IDF]
        X_tr_c = X_tr.fillna(0.0).replace([np.inf, -np.inf], 0.0)
        X_va_c = X_va.fillna(0.0).replace([np.inf, -np.inf], 0.0)
        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=RANDOM_STATE + fold_idx)
        X_tr_qt = csr_matrix(qt.fit_transform(X_tr_c) * 0.25)
        X_va_qt = csr_matrix(qt.transform(X_va_c) * 0.25)

        wvec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        X_tr_w = wvec.fit_transform(corpus_all[tr_idx])
        X_va_w = wvec.transform(corpus_all[va_idx])

        X_tr_comb = hstack([X_tr_qt, X_tr_w]).tocsr()
        X_va_comb = hstack([X_va_qt, X_va_w]).tocsr()
        ridge_full = Ridge(alpha=15.0)
        ridge_full.fit(X_tr_comb, y_tr_log - y_mean)
        oof["Ridge_Full_Text_Tab"][va_idx] = np.exp(ridge_full.predict(X_va_comb) + y_mean) * area_va

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"XGB_RMSE: {mape(y_va_raw, oof['XGB_log_RMSE'][va_idx]):.3f}% | "
            f"XGB_PH: {mape(y_va_raw, oof['XGB_log_PseudoHuber'][va_idx]):.3f}% | "
            f"LGBM_RMSE: {mape(y_va_raw, oof['LGBM_log_RMSE'][va_idx]):.3f}% | "
            f"CB_d5: {mape(y_va_raw, oof['CatBoost_log_RMSE_d5'][va_idx]):.3f}% | "
            f"CB_Hub: {mape(y_va_raw, oof['CatBoost_log_Huber'][va_idx]):.3f}% | "
            f"RidgeFull: {mape(y_va_raw, oof['Ridge_Full_Text_Tab'][va_idx]):.3f}%",
            flush=True,
        )

    print(f"\n=== New Smooth Models 5-Fold OOF MAPE (total {time.time() - t0:.1f}s) ===")
    for m in sorted(new_models, key=lambda k: mape(y_dev, oof[k])):
        print(f"  {m:24s}: {mape(y_dev, oof[m]):.3f}%")

    # Merge with previous OOF predictions
    prev = dict(np.load(CACHE_DIR / "oof_preds_dev.npz"))
    prev.update(oof)
    np.savez(CACHE_DIR / "oof_preds_dev_all20.npz", **prev)
    print(f"\nSaved all 20 models' OOF predictions to {CACHE_DIR / 'oof_preds_dev_all20.npz'}")


if __name__ == "__main__":
    main()
