"""Step 1: Clean 5-fold CV baseline on dev_df (85% of appartments_train.csv).
Compares raw-price RMSE (colleague's objective) vs log(price/area) MAE (MAPE-aligned).
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE
from features import BaselineFeatureBuilder


def evaluate_baseline():
    labeled_df = load_labeled_data()
    dev_df, holdout_df = make_dev_holdout_split(labeled_df)
    print(f"Split: dev_df={len(dev_df)} rows (85%), holdout_df={len(holdout_df)} rows (15%, LOCKED)")

    folds = make_cv_folds(dev_df)
    y_dev = dev_df["price"].values

    configs = [
        ("LGBM (raw price, RMSE)", "raw", lambda: LGBMRegressor(
            n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1
        )),
        ("LGBM (log ppm2, L1/MAE)", "log_ppm2", lambda: LGBMRegressor(
            objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1
        )),
        ("XGB (log ppm2, L1/MAE)", "log_ppm2", lambda: XGBRegressor(
            objective="reg:absoluteerror", n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=-1
        )),
        ("CatBoost (log ppm2, MAE)", "log_ppm2", lambda: CatBoostRegressor(
            loss_function="MAE", iterations=800, learning_rate=0.05, depth=6, random_seed=RANDOM_STATE, verbose=0, allow_writing_files=False
        )),
    ]

    for name, target_mode, model_fn in configs:
        oof = np.zeros(len(dev_df))
        fold_mapes = []

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            fold_train = dev_df.iloc[tr_idx]
            fold_val = dev_df.iloc[va_idx]
            y_tr = fold_train["price"]
            y_va = fold_val["price"].values

            fb = BaselineFeatureBuilder(random_state=RANDOM_STATE)
            X_tr = fb.fit(fold_train, y_tr).transform(fold_train)
            X_va = fb.transform(fold_val)

            model = model_fn()
            if target_mode == "raw":
                model.fit(X_tr, y_tr.values)
                pred = model.predict(X_va)
            elif target_mode == "log_ppm2":
                y_tr_t = np.log(y_tr.values / fold_train["area"].values)
                model.fit(X_tr, y_tr_t)
                pred = np.exp(model.predict(X_va)) * fold_val["area"].values

            oof[va_idx] = pred
            fold_mapes.append(mape(y_va, pred))

        overall = mape(y_dev, oof)
        print(f"{name:28s} | OOF MAPE: {overall:.3f}% | folds: {[round(m, 3) for m in fold_mapes]}")


if __name__ == "__main__":
    evaluate_baseline()
