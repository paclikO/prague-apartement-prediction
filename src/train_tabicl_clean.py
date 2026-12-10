"""Train TabICLv2 on purely deterministic raw + domain features (NO OOF target encodings,
NO spatial kNN, NO OOF Ridge meta-features) so there is zero train-vs-val distribution shift
for in-context attention. Also keeps native categoricals as strings (TabICL handles them natively!).
"""
import inspect
import pickle
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from tabicl import TabICLRegressor

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE
from features import RichFeatureBuilderV2

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v2.pkl"

# Prefixes of OOF / kNN target-derived meta-features to EXCLUDE for clean in-context learning
META_PREFIXES = (
    "knn_", "nn1_", "nn5_", "same_bldg_", "te_", "oof_", "text_nn1_", "text_knn_",
    "construction_", "condition_", "ownership_", "layout_",  # use native categorical strings instead!
)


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

    oof_tabicl_clean = np.zeros(len(dev_df))

    for fold_idx, fc in enumerate(cached_folds):
        ft = time.time()
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]

        X_tr_num = fc["X_tr_num"]
        X_va_num = fc["X_va_num"]
        X_tr_cat = fc["X_tr_cat"]
        X_va_cat = fc["X_va_cat"]

        # Keep only deterministic numeric features (zero target-derived meta-features)
        clean_num_cols = [
            c for c in X_tr_num.columns
            if not any(c.startswith(p) for p in META_PREFIXES)
        ]

        # Combine deterministic numeric features + native categorical columns (excluding ultra-high-card street? keep neighborhood/district/layout/construction/condition/ownership/elevator)
        keep_cats = [
            "cat_district", "cat_neighborhood", "cat_layout",
            "cat_construction", "cat_condition", "cat_ownership", "cat_elevator",
        ]
        X_tr = pd.concat(
            [X_tr_num[clean_num_cols].reset_index(drop=True), X_tr_cat[keep_cats].reset_index(drop=True)],
            axis=1,
        )
        X_va = pd.concat(
            [X_va_num[clean_num_cols].reset_index(drop=True), X_va_cat[keep_cats].reset_index(drop=True)],
            axis=1,
        )

        if fold_idx == 0:
            print(f"TabICLv2_clean feature count: {X_tr.shape[1]} ({len(clean_num_cols)} num + {len(keep_cats)} cat)", flush=True)

        y_tr_raw, y_va_raw = y_dev[tr_idx], y_dev[va_idx]
        area_tr, area_va = area_dev[tr_idx], area_dev[va_idx]
        y_tr_log = np.log(y_tr_raw / area_tr)

        model = make_tabicl(RANDOM_STATE + 50 + fold_idx)
        model.fit(X_tr, y_tr_log)
        pred_log = model.predict(X_va)
        oof_tabicl_clean[va_idx] = np.exp(pred_log) * area_va

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"TabICLv2_clean_log: {mape(y_va_raw, oof_tabicl_clean[va_idx]):.3f}%",
            flush=True,
        )

    overall = mape(y_dev, oof_tabicl_clean)
    print(f"\n=== TabICLv2_clean_log 5-Fold OOF MAPE on dev_df: {overall:.3f}% (total {time.time() - t0:.1f}s) ===", flush=True)

    # Merge into OOF archive
    prev_path = CACHE_DIR / "oof_preds_dev_with_tabicl.npz"
    prev = dict(np.load(prev_path))
    prev["TabICLv2_clean_log"] = oof_tabicl_clean
    np.savez(prev_path, **prev)
    print(f"Updated {prev_path} with TabICLv2_clean_log", flush=True)


if __name__ == "__main__":
    main()
