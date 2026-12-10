"""Step 2: Evaluate RichFeatureBuilder on 5-fold CV of dev_df (85% of appartments_train.csv)."""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE
from features import RichFeatureBuilder


def main():
    t0 = time.time()
    labeled_df = load_labeled_data()
    dev_df, _ = make_dev_holdout_split(labeled_df)
    folds = make_cv_folds(dev_df)
    y_dev = dev_df["price"].values

    oof_preds = {
        "LGBM_L1": np.zeros(len(dev_df)),
        "XGB_L1": np.zeros(len(dev_df)),
        "CatBoost_MAE": np.zeros(len(dev_df)),
    }

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ft = time.time()
        fold_train = dev_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = dev_df.iloc[va_idx].reset_index(drop=True)
        y_tr = fold_train["price"]
        y_tr_log_ppm2 = np.log(y_tr.values / fold_train["area"].values)

        fb = RichFeatureBuilder(random_state=RANDOM_STATE + fold_idx)
        X_tr = fb.fit_transform_train(fold_train, y_tr)
        X_va = fb.transform(fold_val)

        if fold_idx == 0:
            print(f"RichFeatureBuilder produced {X_tr.shape[1]} features.")

        # 1. LightGBM L1
        lgbm = LGBMRegressor(
            objective="regression_l1",
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=RANDOM_STATE + fold_idx,
            verbose=-1,
            n_jobs=-1,
        )
        lgbm.fit(X_tr, y_tr_log_ppm2)
        oof_preds["LGBM_L1"][va_idx] = np.exp(lgbm.predict(X_va)) * fold_val["area"].values

        # 2. XGBoost L1
        xgb = XGBRegressor(
            objective="reg:absoluteerror",
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=RANDOM_STATE + fold_idx,
            n_jobs=-1,
        )
        xgb.fit(X_tr, y_tr_log_ppm2)
        oof_preds["XGB_L1"][va_idx] = np.exp(xgb.predict(X_va)) * fold_val["area"].values

        # 3. CatBoost MAE
        cb = CatBoostRegressor(
            loss_function="MAE",
            iterations=1500,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE + fold_idx,
            verbose=0,
            allow_writing_files=False,
        )
        cb.fit(X_tr, y_tr_log_ppm2)
        oof_preds["CatBoost_MAE"][va_idx] = np.exp(cb.predict(X_va)) * fold_val["area"].values

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            + " | ".join(
                f"{k}: {mape(fold_val['price'].values, v[va_idx]):.3f}%"
                for k, v in oof_preds.items()
            )
        )

    print("\n=== 5-Fold OOF MAPE on dev_df (RichFeatureBuilder) ===")
    for k, v in oof_preds.items():
        print(f"{k:18s}: {mape(y_dev, v):.3f}%")

    blend = (oof_preds["LGBM_L1"] + oof_preds["XGB_L1"] + oof_preds["CatBoost_MAE"]) / 3.0
    print(f"{'Equal 3-GBDT Blend':18s}: {mape(y_dev, blend):.3f}%  (total time: {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
