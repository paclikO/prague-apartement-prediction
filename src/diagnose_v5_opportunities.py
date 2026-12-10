"""Diagnose top residual errors of the 8.013% 5-paradigm ensemble on dev_df (NEVER touch holdout!)
and test candidate V5 text/area feature correlations with residual error.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

from data import load_labeled_data, make_dev_holdout_split, mape

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def parse_text_areas(text: str) -> list[float]:
    if not isinstance(text, str):
        return []
    matches = re.findall(r"(\d+(?:[.,]\d+)?)\s*(?:m2|m²|m\s*2)\b", text.lower())
    vals = []
    for m in matches:
        try:
            v = float(m.replace(",", "."))
            if 10.0 <= v <= 400.0:
                vals.append(v)
        except ValueError:
            pass
    return vals


def main():
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values

    lk = dict(np.load(CACHE_DIR / "holdout_verification_linear_kernel.npz"))
    prev = dict(np.load(CACHE_DIR / "holdout_verification_4paradigm.npz"))

    # Reconstruct 5-paradigm blend (c=0.98915, weights from compare_all_paradigms)
    # TabICL=0, CatBoost=1, LGBM=2, ResNet=6
    log_pred = (
        0.4249 * np.log(lk["oof_KRR_Composite_MKL"])
        + 0.3587 * np.log(prev["P_oof"][:, 0])
        + 0.1449 * np.log(prev["P_oof"][:, 2])
        + 0.0609 * np.log(prev["P_oof"][:, 6])
        + 0.0106 * np.log(lk["oof_SVR_Composite_MKL"])
    )
    y_pred = 0.98915 * np.exp(log_pred)
    ape = np.abs(y_dev - y_pred) / y_dev * 100.0
    signed_err = (y_pred - y_dev) / y_dev * 100.0

    print(f"5-Paradigm dev_df OOF MAPE: {mape(y_dev, y_pred):.3f}%")
    print(f"Median APE: {np.median(ape):.2f}% | P75: {np.percentile(ape, 75):.2f}% | P90: {np.percentile(ape, 90):.2f}% | P95: {np.percentile(ape, 95):.2f}%")
    print(f"Rows with APE > 25%: {(ape > 25).sum()} ({(ape > 25).mean()*100:.1f}%), contributing {ape[ape > 25].sum() / ape.sum() * 100:.1f}% of total MAPE")

    # Segment breakdown
    print("\n--- Segment MAPE Breakdown (dev_df) ---")
    for col in ["ownership", "condition", "construction"]:
        grp = pd.DataFrame({"g": dev_df[col].fillna("NA"), "ape": ape, "err": signed_err}).groupby("g").agg(
            n=("ape", "count"), mape=("ape", "mean"), bias=("err", "mean")
        ).sort_values("mape", ascending=False)
        print(f"\nBy {col}:")
        print(grp.to_string(float_format=lambda x: f"{x:6.2f}"))

    # Check text-extracted areas vs structured area
    text_max_area = []
    text_min_area = []
    text_closest_diff = []
    text_n_areas = []
    for a, t in zip(dev_df["area"].values, dev_df["text"].fillna("").values):
        vals = parse_text_areas(t)
        text_n_areas.append(len(vals))
        if vals:
            text_max_area.append(max(vals))
            text_min_area.append(min(vals))
            closest = min(vals, key=lambda v: abs(v - a))
            text_closest_diff.append((closest - a) / max(a, 1.0))
        else:
            text_max_area.append(a)
            text_min_area.append(a)
            text_closest_diff.append(0.0)

    ratio_max = np.array(text_max_area) / np.maximum(dev_df["area"].values, 1.0)
    ratio_min = np.array(text_min_area) / np.maximum(dev_df["area"].values, 1.0)
    print("\n--- Candidate V5 Area-in-Text Signals ---")
    print(f"Listings with area in text: {(np.array(text_n_areas) > 0).mean()*100:.1f}%")
    print(f"Corr(signed_err, log(max_text_area/area)): {np.corrcoef(signed_err, np.log(np.clip(ratio_max, 0.2, 5.0)))[0,1]:.4f}")
    print(f"Corr(signed_err, log(min_text_area/area)): {np.corrcoef(signed_err, np.log(np.clip(ratio_min, 0.2, 5.0)))[0,1]:.4f}")
    big_diff = np.abs(np.array(text_closest_diff)) > 0.15
    print(f"Rows where closest text m2 differs >15% from area: {big_diff.sum()} | Mean APE: {ape[big_diff].mean():.2f}% vs {ape[~big_diff].mean():.2f}%")

    # Check installed NLP packages
    print("\n--- Installed Optional Packages ---")
    for pkg in ["sentence_transformers", "transformers", "lightgbm", "catboost", "xgboost", "scipy"]:
        try:
            __import__(pkg)
            print(f"  {pkg}: YES")
        except ImportError:
            print(f"  {pkg}: no")


if __name__ == "__main__":
    main()
