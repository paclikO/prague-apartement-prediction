"""Train TabICLv2 (open-weights tabular foundation model) on cached 5-fold RichFeatureBuilderV2 dev_df.

To keep CPU inference fast and clean (avoiding sparse one-hot noise), each fold selects the
top-K features strictly on that fold's training split via LightGBM gain importance before
passing (X_tr, y_tr_log) as the in-context prompt to TabICLRegressor.
"""
import inspect
import pickle
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from tabicl import TabICLRegressor

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v2.pkl"
TOP_K_FEATURES = 70


def make_tabicl(seed: int) -> TabICLRegressor:
    sig = inspect.signature(TabICLRegressor.__init__)
    kwargs = {}
    if "device" in sig.parameters:
        kwargs["device"] = "cpu"
    if "n_estimators" in sig.parameters:
        kwargs["n_estimators"] = 8
    if "random_state" in sig.parameters:
        kwargs["random_state"] = seed
    if "verbose" in sig.parameters:
        kwargs["verbose"] = False
    return TabICLRegressor(**kwargs)


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)
    print(f"Loaded cached 5-fold features in {time.time() - t0:.1f}s", flush=True)

    oof_tabicl_log = np.zeros(len(dev_df))

    for fold_idx, fc in enumerate(cached_folds):
        ft = time.time()
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        X_tr = fc["X_tr_num"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
        X_va = fc["X_va_num"].fillna(0.0).replace([np.inf, -np.inf], 0.0)

        y_tr_raw, y_va_raw = y_dev[tr_idx], y_dev[va_idx]
        area_tr, area_va = area_dev[tr_idx], area_dev[va_idx]
        y_tr_log = np.log(y_tr_raw / area_tr)

        # Leak-free top-K feature selection strictly inside training fold
        selector = LGBMRegressor(
            objective="regression", n_estimators=300, learning_rate=0.04,
            num_leaves=31, subsample=0.8, colsample_bytree=0.7,
            random_state=RANDOM_STATE + fold_idx, verbose=-1, n_jobs=-1,
        )
        selector.fit(X_tr, y_tr_log)
        imp = pd.Series(selector.booster_.feature_importance(importance_type="gain"), index=X_tr.columns)
        top_cols = list(imp.sort_values(ascending=False).head(TOP_K_FEATURES).index)

        model = make_tabicl(RANDOM_STATE + fold_idx)
        model.fit(X_tr[top_cols], y_tr_log)
        pred_log = model.predict(X_va[top_cols])
        oof_tabicl_log[va_idx] = np.exp(pred_log) * area_va

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"TabICLv2_log (top {TOP_K_FEATURES} feats): {mape(y_va_raw, oof_tabicl_log[va_idx]):.3f}%",
            flush=True,
        )

    overall = mape(y_dev, oof_tabicl_log)
    print(f"\n=== TabICLv2_log 5-Fold OOF MAPE on dev_df: {overall:.3f}% (total {time.time() - t0:.1f}s) ===", flush=True)

    # Merge into full OOF predictions archive
    prev_path = CACHE_DIR / "oof_preds_dev_all20.npz"
    prev = dict(np.load(prev_path)) if prev_path.exists() else {"y_dev": y_dev}
    prev["TabICLv2_log"] = oof_tabicl_log
    out_path = CACHE_DIR / "oof_preds_dev_with_tabicl.npz"
    np.savez(out_path, **prev)
    print(f"Saved merged OOF predictions to {out_path}", flush=True)


if __name__ == "__main__":
    main()
