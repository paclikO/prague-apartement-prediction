"""Quick check: CatBoost with native text_features + cat_features + error analysis on dev_df."""
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE
from features import parse_address_series, parse_layout_features, extract_text_regex_features, CONDITION_ORDER, LANDMARKS, POI_NEAREST_COLS
from sklearn.metrics.pairwise import haversine_distances


def build_cb_native_df(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    out = pd.DataFrame(index=df.index)
    out["gps_lat"] = df["gps_lat"].astype(float)
    out["gps_lon"] = df["gps_lon"].astype(float)
    out["coord_sum"] = out["gps_lat"] + out["gps_lon"]
    out["coord_diff"] = out["gps_lat"] - out["gps_lon"]

    coords_rad = np.radians(df[["gps_lat", "gps_lon"]].values)
    for lm_name, (lm_lat, lm_lon) in LANDMARKS.items():
        out[f"dist_{lm_name}_km"] = (
            haversine_distances(coords_rad, np.radians([[lm_lat, lm_lon]]))[:, 0] * 6371.0
        )

    area = df["area"].astype(float)
    out["area"] = area
    out["area_log"] = np.log1p(area)
    lf = parse_layout_features(df["layout"])
    out["n_rooms"] = lf["n_rooms"]
    out["is_kk"] = lf["is_kk"]
    out["area_per_room"] = area / np.maximum(lf["n_rooms"], 1.0)

    out["floor"] = df["floor"].astype(float)
    out["total_floors"] = df["total_floors"].astype(float)
    out["floor_ratio"] = out["floor"] / np.maximum(out["total_floors"].fillna(out["floor"]), 1.0)
    out["balcony_area"] = df["balcony_area"].clip(upper=100.0)
    out["cellar_area"] = df["cellar_area"].clip(upper=30.0)
    out["has_parking"] = df["parking"].notna().astype(float)
    out["condition_ord"] = df["condition"].map(CONDITION_ORDER).fillna(3.0)

    for col in POI_NEAREST_COLS:
        out[col] = df[col].astype(float)

    fs = pd.to_datetime(df["first_seen"])
    ls = pd.to_datetime(df["last_seen"])
    ref = pd.Timestamp("2025-06-27")
    out["first_seen_day"] = (fs - ref).dt.days.astype(float)
    out["last_seen_day"] = (ls - ref).dt.days.astype(float)
    out["days_on_market"] = np.maximum((ls - fs).dt.days.astype(float), 0.0)

    txt_feats = extract_text_regex_features(df)
    out = pd.concat([out, txt_feats], axis=1)

    streets, districts, neighborhoods = parse_address_series(df["address"])
    out["street"] = streets.astype(str)
    out["district"] = districts.astype(str)
    out["neighborhood"] = neighborhoods.astype(str)
    out["layout"] = df["layout"].fillna("NA").astype(str)
    out["construction"] = df["construction"].fillna("NA").astype(str)
    out["condition"] = df["condition"].fillna("NA").astype(str)
    out["ownership"] = df["ownership"].fillna("NA").astype(str)
    out["elevator"] = df["elevator"].fillna("NA").astype(str)

    out["address_text"] = df["address"].fillna("").astype(str)
    out["advert_text"] = df["text"].fillna("").astype(str)

    cat_cols = ["street", "district", "neighborhood", "layout", "construction", "condition", "ownership", "elevator"]
    text_cols = ["address_text", "advert_text"]
    return out, cat_cols, text_cols


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    folds = make_cv_folds(dev_df)
    y_dev = dev_df["price"].values

    X_all, cat_cols, text_cols = build_cb_native_df(dev_df)

    oof_mae = np.zeros(len(dev_df))
    oof_mape = np.zeros(len(dev_df))

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        X_tr, X_va = X_all.iloc[tr_idx], X_all.iloc[va_idx]
        y_tr = y_dev[tr_idx]
        y_va = y_dev[va_idx]
        area_tr = dev_df["area"].values[tr_idx]
        area_va = dev_df["area"].values[va_idx]

        # 1. CatBoost native text+cat, MAE on log(ppm2)
        tr_pool = Pool(X_tr, np.log(y_tr / area_tr), cat_features=cat_cols, text_features=text_cols)
        va_pool = Pool(X_va, np.log(y_va / area_va), cat_features=cat_cols, text_features=text_cols)
        cb1 = CatBoostRegressor(
            loss_function="MAE",
            iterations=2000,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE + fold_idx,
            verbose=0,
            allow_writing_files=False,
        )
        cb1.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=150, verbose=False)
        oof_mae[va_idx] = np.exp(cb1.predict(va_pool)) * area_va

        # 2. CatBoost native text+cat, direct MAPE on raw price
        tr_pool_p = Pool(X_tr, y_tr, cat_features=cat_cols, text_features=text_cols)
        va_pool_p = Pool(X_va, y_va, cat_features=cat_cols, text_features=text_cols)
        cb2 = CatBoostRegressor(
            loss_function="MAPE",
            iterations=2000,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE + fold_idx,
            verbose=0,
            allow_writing_files=False,
        )
        cb2.fit(tr_pool_p, eval_set=va_pool_p, early_stopping_rounds=150, verbose=False)
        oof_mape[va_idx] = cb2.predict(va_pool_p)

        print(
            f"Fold {fold_idx+1}/5 | CB_native_log_MAE: {mape(y_va, oof_mae[va_idx]):.3f}% | "
            f"CB_native_raw_MAPE: {mape(y_va, oof_mape[va_idx]):.3f}%",
            flush=True,
        )

    print(f"\nCB_native (log ppm2 MAE): {mape(y_dev, oof_mae):.3f}%")
    print(f"CB_native (raw MAPE):     {mape(y_dev, oof_mape):.3f}%")
    print(f"50/50 Blend:              {mape(y_dev, 0.5*oof_mae + 0.5*oof_mape):.3f}% ({time.time()-t0:.1f}s)")

    # Error analysis on worst 15 predictions
    err_pct = np.abs(y_dev - oof_mae) / y_dev * 100.0
    err_df = dev_df[["id", "address", "layout", "area", "ownership", "condition", "construction", "price"]].copy()
    err_df["pred"] = oof_mae.round(0)
    err_df["err_%"] = err_pct.round(1)
    err_df["text_snip"] = dev_df["text"].str.replace(r"\s+", " ", regex=True).str.slice(0, 120)
    print("\n=== Top 15 worst OOF errors (CB_native_log_MAE) ===")
    print(err_df.nlargest(15, "err_%")[["id", "layout", "area", "ownership", "condition", "price", "pred", "err_%", "text_snip"]].to_string(index=False))


if __name__ == "__main__":
    main()
