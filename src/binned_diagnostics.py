"""Binned partial-effect regression on dev_df to discover optimal non-linear parametrizations
of continuous features for log(price / area), controlling for location, ownership, condition,
construction, and layout.
"""
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import haversine_distances

from data import load_labeled_data, make_dev_holdout_split
from features import LANDMARKS, parse_address_series

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def main():
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y = np.log(dev_df["price"].values / dev_df["area"].values)

    # Compute continuous candidates on dev_df
    df = pd.DataFrame(index=dev_df.index)
    df["area"] = dev_df["area"].astype(float)
    df["floor"] = dev_df["floor"].astype(float)
    tf = dev_df["total_floors"].fillna(dev_df["total_floors"].median())
    df["total_floors"] = np.maximum(tf, df["floor"])
    df["floor_ratio"] = df["floor"] / np.maximum(df["total_floors"], 1.0)
    df["balcony_area"] = dev_df["balcony_area"].clip(upper=dev_df["balcony_area"].quantile(0.99)).fillna(0.0)
    df["cellar_area"] = dev_df["cellar_area"].clip(upper=30.0).fillna(0.0)

    coords_rad = np.radians(dev_df[["gps_lat", "gps_lon"]].values)
    df["dist_old_town_km"] = haversine_distances(coords_rad, np.radians([LANDMARKS["old_town"]]))[:, 0] * 6371.0
    df["poi_transport_nearest"] = dev_df["poi_transport_nearest"].fillna(dev_df["poi_transport_nearest"].median())
    df["poi_restaurant_nearest"] = dev_df["poi_restaurant_nearest"].fillna(dev_df["poi_restaurant_nearest"].median())

    fs = pd.to_datetime(dev_df["first_seen"])
    ls = pd.to_datetime(dev_df["last_seen"])
    df["first_seen_day"] = (fs - pd.Timestamp("2025-06-27")).dt.days.astype(float)
    df["days_on_market"] = np.maximum((ls - fs).dt.days.astype(float), 0.0)
    df["text_len"] = dev_df["text"].fillna("").str.len().astype(float)

    # Control variables (neighborhood, ownership, condition, construction, layout)
    _, districts, neighborhoods = parse_address_series(dev_df["address"])
    controls = pd.get_dummies(
        pd.DataFrame({
            "neighborhood": neighborhoods,
            "ownership": dev_df["ownership"],
            "condition": dev_df["condition"],
            "construction": dev_df["construction"],
            "layout": dev_df["layout"],
        }),
        drop_first=True,
        dtype=float,
    )

    cont_cols = [
        "area", "floor", "total_floors", "floor_ratio",
        "balcony_area", "cellar_area", "dist_old_town_km",
        "poi_transport_nearest", "poi_restaurant_nearest",
        "first_seen_day", "days_on_market", "text_len",
    ]

    # Bin every continuous variable into quantile bins (with 0-bin separated for zero-inflated vars)
    bin_dfs = []
    bin_meta = {}
    for col in cont_cols:
        s = df[col]
        if col in ("balcony_area", "cellar_area", "days_on_market"):
            # Separate exact 0 as bin 0, then 6 quantiles of positive values
            pos = s[s > 0]
            q_edges = np.unique(np.quantile(pos, np.linspace(0, 1, 7)))
            edges = np.concatenate([[-0.01, 0.001], q_edges[1:]])
            edges[-1] += 1e-3
            binned = pd.cut(s, bins=edges, include_lowest=True)
        else:
            binned = pd.qcut(s, q=8, duplicates="drop")
        cats = binned.cat.categories
        centers = [float(s[binned == cat].median()) for cat in cats]
        counts = [int((binned == cat).sum()) for cat in cats]
        d = pd.get_dummies(binned, prefix=col, dtype=float)
        bin_dfs.append(d)
        bin_meta[col] = (list(d.columns), centers, counts)

    X = pd.concat([controls] + bin_dfs, axis=1)
    model = Ridge(alpha=5.0)
    model.fit(X, y)
    coefs = pd.Series(model.coef_, index=X.columns)

    # Print numerical trends & plot 3x4 grid
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    axes = axes.ravel()

    print("=== Binned Partial-Effect Regression on log(price/area) (dev_df, Ridge alpha=5.0) ===")
    for idx, col in enumerate(cont_cols):
        col_names, centers, counts = bin_meta[col]
        b_vals = coefs[col_names].values
        # Center around mean bin effect for clean interpretation (in % price/m2)
        b_pct = (np.exp(b_vals - np.mean(b_vals)) - 1.0) * 100.0
        span = b_pct.max() - b_pct.min()
        print(f"\n{col} (effect span = {span:.1f}%):")
        for c_val, bp, cnt in zip(centers, b_pct, counts):
            print(f"  bin_med={c_val:8.2f} (n={cnt:4d}) -> {bp:+6.2f}%")

        ax = axes[idx]
        ax.plot(centers, b_pct, marker="o", lw=2.2, color="#2b6cb0")
        ax.axhline(0, color="gray", ls="--", lw=0.9)
        ax.set_title(f"{col} (span: {span:.1f}%)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Bin Median")
        ax.set_ylabel("Partial Effect on price/m² (%)")

    fig.suptitle("Figure 7: Controlled Binned Partial-Effect Curves on log(price/m²) (dev_df)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.6, w_pad=1.2)
    fig.savefig(FIG_DIR / "07_binned_parametrization_diagnostics.png")
    plt.close(fig)
    print(f"\nSaved binned diagnostic plot to {FIG_DIR / '07_binned_parametrization_diagnostics.png'}")


if __name__ == "__main__":
    main()
