"""Generate diagnostic EDA, spatial, NLP, model-diversity, residual, and progression plots
as visual complements to METHODOLOGY.md. Saves PNGs to figures/.
"""
import pickle
import re
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.metrics.pairwise import haversine_distances

from data import load_labeled_data, load_submission_data, make_dev_holdout_split, mape, RANDOM_STATE
from features import LANDMARKS, TEXT_PATTERNS, parse_address_series

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "cache"
FIG_DIR = ROOT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


def fig01_target_and_distributions(dev_df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ppm2 = dev_df["price"] / dev_df["area"]
    log_ppm2 = np.log(ppm2)

    # A: Raw price vs log(ppm2)
    ax = axes[0, 0]
    sns.histplot(dev_df["price"] / 1e6, bins=40, kde=True, color="#2b6cb0", ax=ax)
    ax.axvline(dev_df["price"].median() / 1e6, color="#e53e3e", ls="--", lw=1.5, label=f"Median: {dev_df['price'].median()/1e6:.2f}M")
    ax.axvline(dev_df["price"].mean() / 1e6, color="#dd6b20", ls=":", lw=1.5, label=f"Mean: {dev_df['price'].mean()/1e6:.2f}M")
    ax.set_title("A. Raw Asking Price Distribution (Right-Skewed)")
    ax.set_xlabel("Price (Million CZK)")
    ax.legend()

    ax = axes[0, 1]
    sns.histplot(log_ppm2, bins=40, kde=True, color="#2f855a", ax=ax)
    ax.axvline(np.median(log_ppm2), color="#e53e3e", ls="--", lw=1.5, label=f"Median: {np.median(log_ppm2):.2f} ({np.exp(np.median(log_ppm2))/1e3:.0f}k/m²)")
    ax.set_title("B. Transformed Target: log(price / area) (Near-Gaussian)")
    ax.set_xlabel("log(CZK / m²)")
    ax.legend()

    # C: Price vs Area colored by Ownership
    ax = axes[1, 0]
    for own, col, alpha in [("Osobní", "#3182ce", 0.35), ("Družstevní", "#e53e3e", 0.65)]:
        sub = dev_df[dev_df["ownership"] == own]
        ax.scatter(sub["area"], sub["price"] / 1e6, s=14, alpha=alpha, color=col, label=f"{own} (n={len(sub)})")
    ax.set_title("C. Price vs. Floor Area by Ownership (Note Low-Price Družstevní Cluster)")
    ax.set_xlabel("Floor Area (m²)")
    ax.set_ylabel("Price (Million CZK)")
    ax.legend()

    # D: Price/m² by Condition & Ownership
    ax = axes[1, 1]
    order = ["Špatný", "Před rekonstrukcí", "Průměrný", "Velmi dobrý", "Nový"]
    sub = dev_df[dev_df["condition"].isin(order)].copy()
    sub["ppm2_k"] = sub["price"] / sub["area"] / 1000.0
    sns.boxplot(data=sub, x="condition", y="ppm2_k", hue="ownership", order=order,
                palette={"Osobní": "#63b3ed", "Družstevní": "#fc8181"}, showfliers=False, ax=ax)
    ax.set_title("D. Price/m² by Condition & Ownership (Družstevní + Nový Anomaly!)")
    ax.set_xlabel("")
    ax.set_ylabel("Price per m² (k CZK)")
    ax.tick_params(axis="x", rotation=18)

    fig.suptitle("Figure 1: Target Distributions, Area Scaling & Cooperative New-Build Anomaly (dev_df, n=4,250)", fontsize=13, fontweight="bold", y=1.01)
    fig.savefig(FIG_DIR / "01_target_and_distributions.png")
    plt.close(fig)


def fig02_prague_spatial_and_temporal(dev_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    ppm2_k = (dev_df["price"] / dev_df["area"]) / 1000.0
    vmin, vmax = np.percentile(ppm2_k, [5, 95])

    # A: Prague GPS Map
    ax = axes[0]
    sc = ax.scatter(
        dev_df["gps_lon"], dev_df["gps_lat"],
        c=np.clip(ppm2_k, vmin, vmax), cmap="turbo", s=10, alpha=0.65
    )
    for name, (lat, lon) in LANDMARKS.items():
        if name in ("old_town", "andel", "karlin", "vinohrady", "dejvice", "vysehrad"):
            ax.scatter([lon], [lat], marker="*", s=110, color="black", edgecolor="white", zorder=5)
            ax.annotate(name.replace("_", " ").title(), (lon, lat), xytext=(4, 4),
                        textcoords="offset points", fontsize=8, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, ec="none"))
    plt.colorbar(sc, ax=ax, label="Price / m² (k CZK, 5–95% clipped)")
    ax.set_title("A. Prague Apartment Price/m² Spatial Map")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    # B: Radial decay from Old Town Square
    ax = axes[1]
    coords_rad = np.radians(dev_df[["gps_lat", "gps_lon"]].values)
    dist_km = haversine_distances(coords_rad, np.radians([LANDMARKS["old_town"]]))[:, 0] * 6371.0
    bins = np.linspace(0, 14, 29)
    bin_idx = np.digitize(dist_km, bins)
    bx, bmed, b25, b75 = [], [], [], []
    for b in range(1, len(bins)):
        m = bin_idx == b
        if m.sum() >= 15:
            bx.append(0.5 * (bins[b - 1] + bins[b]))
            bmed.append(np.median(ppm2_k[m]))
            b25.append(np.percentile(ppm2_k[m], 25))
            b75.append(np.percentile(ppm2_k[m], 75))
    ax.scatter(dist_km, ppm2_k, s=6, alpha=0.12, color="#718096")
    ax.plot(bx, bmed, color="#c53030", lw=2.5, label="Binned Median")
    ax.fill_between(bx, b25, b75, color="#fc8181", alpha=0.35, label="IQR (25–75%)")
    ax.set_ylim(50, 320)
    ax.set_xlim(0, 14)
    ax.set_title("B. Price/m² Decay vs. Distance to Old Town")
    ax.set_xlabel("Distance to Old Town Square (km)")
    ax.set_ylabel("Price / m² (k CZK)")
    ax.legend()

    # C: Temporal trend (first_seen month + days on market)
    ax = axes[2]
    fs = pd.to_datetime(dev_df["first_seen"])
    ls = pd.to_datetime(dev_df["last_seen"])
    dom = np.maximum((ls - fs).dt.days, 0)
    tmp = pd.DataFrame({"month": fs.dt.month, "ppm2_k": ppm2_k, "dom": dom})
    mstats = tmp.groupby("month")["ppm2_k"].agg(["median", "count"])
    bars = ax.bar(mstats.index.astype(str), mstats["median"], color="#4299e1", alpha=0.85)
    for bar, (_, row) in zip(bars, mstats.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, row["median"] + 0.8, f"{row['median']:.1f}k\n(n={int(row['count'])})",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(135, 162)
    ax.set_title("C. 2025 Price/m² Drift by Listing Month (first_seen)")
    ax.set_xlabel("Month (2025)")
    ax.set_ylabel("Median Price / m² (k CZK)")

    fig.suptitle("Figure 2: Prague Price Geography, Distance Decay & 2025 Temporal Drift (dev_df)", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "02_prague_spatial_and_temporal.png")
    plt.close(fig)


def fig03_text_signals_and_features(dev_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # A: Diverging bar chart of Czech text keyword effects
    ppm2 = dev_df["price"] / dev_df["area"]
    med_all = ppm2.median()
    text_lower = dev_df["text"].fillna("").str.lower()

    selected_kws = [
        ("anuita", r"anuit"),
        ("dražba / aukce", r"dražb|aukc|exekuc|insolven"),
        ("věcné břemeno", r"věcné břemeno|dožití|doživotn"),
        ("před rekonstrukcí", r"před rekonstrukcí|k rekonstrukci|původním stavu|původní stav"),
        ("lodžie (panelák)", r"lodži"),
        ("postoupení smlouvy", r"postoupen[ií]|odkup\w*\s+smlouv"),
        ("spoluvlastnický podíl", r"spoluvlastn|ideáln\w+\s+podíl|podíl\s+\d/\d"),
        ("garáž / stání", r"garáž|parkovací stání|parkovací místo"),
        ("klimatizace", r"klimatizac"),
        ("předzahrádka", r"předzahrádk|zahrádk"),
        ("terasa", r"teras"),
        ("novostavba / projekt", r"novostavb|developersk|rezidenc|kolaudac|projektu"),
        ("PENB A/B", r"(?:třída|penb|energetická\s+náročnost)\s*[:\-]?\s*[ab]\b"),
        ("luxusní / nadstandard", r"luxusn|nadstandard|penthouse|designov|prémiov"),
        ("podlahové vytápění", r"podlahov\w+\s+(?:vytápěn|topen)"),
        ("recepce / ostraha", r"recepc|ostraha|24/7|non-stop"),
        ("rekuperace", r"rekuperac"),
        ("premium rezidence", r"v tower|central park|marina|docks|smíchov city|tulipa|hagibor"),
    ]
    rows = []
    for label, pat in selected_kws:
        m = text_lower.str.contains(pat, regex=True)
        n = int(m.sum())
        if n >= 5:
            diff = (ppm2[m].median() / med_all - 1.0) * 100.0
            rows.append((f"{label} (n={n})", diff))
    kw_df = pd.DataFrame(rows, columns=["label", "diff"]).sort_values("diff")

    ax = axes[0]
    colors = ["#e53e3e" if v < 0 else "#2f855a" for v in kw_df["diff"]]
    ax.barh(kw_df["label"], kw_df["diff"], color=colors, alpha=0.85)
    ax.axvline(0, color="black", lw=1)
    ax.set_title("A. Czech Advert Text Keyword Effects on Median Price/m²")
    ax.set_xlabel("% Difference vs. Overall Median Price/m² (150k CZK/m²)")

    # B: Top 20 LightGBM Gain Feature Importances on cached dev Fold 1
    with open(CACHE_DIR / "dev_folds_v2.pkl", "rb") as f:
        fc0 = pickle.load(f)[0]
    X_tr = fc0["X_tr_num"]
    y_tr = np.log(dev_df["price"].values[fc0["tr_idx"]] / dev_df["area"].values[fc0["tr_idx"]])
    lgbm = LGBMRegressor(
        objective="huber", alpha=0.15, n_estimators=600, learning_rate=0.03,
        num_leaves=31, subsample=0.8, colsample_bytree=0.65, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1
    ).fit(X_tr, y_tr)
    imp = pd.Series(lgbm.booster_.feature_importance(importance_type="gain"), index=X_tr.columns)
    imp_pct = (imp / imp.sum() * 100.0).sort_values(ascending=True).tail(20)

    ax = axes[1]
    ax.barh(imp_pct.index, imp_pct.values, color="#3182ce", alpha=0.85)
    ax.set_title("B. Top 20 Features by LightGBM Gain Importance (%)")
    ax.set_xlabel("Share of Total Split Gain (%)")

    fig.suptitle("Figure 3: Czech Advert NLP Signal Strength & Top Engineered Features (dev_df)", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "03_text_signals_and_features.png")
    plt.close(fig)


def fig04_model_leaderboard_and_diversity():
    data = np.load(CACHE_DIR / "oof_preds_dev_with_tabicl.npz")
    y_dev = data["y_dev"]
    names = [k for k in data.files if k != "y_dev" and np.all(np.isfinite(data[k])) and mape(y_dev, data[k]) < 15.0]
    scores = pd.DataFrame([(m, mape(y_dev, data[m])) for m in names], columns=["Model", "MAPE"]).sort_values("MAPE", ascending=False)

    def family_color(m):
        if "TabICL" in m:
            return "#805ad5"
        if "CatBoost" in m:
            return "#dd6b20"
        if "LGBM" in m:
            return "#2f855a"
        if "XGB" in m:
            return "#3182ce"
        if "Ridge" in m or "Linear" in m or "MLP" in m:
            return "#d53f8c"
        return "#718096"

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # A: Leaderboard bar chart
    ax = axes[0]
    cols = [family_color(m) for m in scores["Model"]]
    bars = ax.barh(scores["Model"], scores["MAPE"], color=cols, alpha=0.88)
    ax.axvline(8.186, color="#c53030", ls="--", lw=1.8, label="V3 Nested CV Ensemble (8.186%)")
    ax.axvline(7.940, color="#1a202c", ls="-.", lw=1.8, label="Locked Holdout Ensemble (7.940%)")
    for bar, val in zip(bars, scores["MAPE"]):
        ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2, f"{val:.3f}%", va="center", fontsize=8)
    ax.set_xlim(7.6, 10.25)
    ax.set_title("A. 20-Model 5-Fold OOF MAPE Leaderboard (dev_df, Color = Family)")
    ax.set_xlabel("5-Fold OOF MAPE (%)")
    ax.legend(loc="lower right", fontsize=8.5)

    # B: Error correlation heatmap across diverse families
    key_models = [
        "TabICLv2_clean_log", "CatBoost_log_RMSE_d5", "CatBoost_log_RMSE_d7",
        "LGBM_log_Huber", "LGBM_log_RMSE", "XGB_log_RMSE",
        "ExtraTrees_log", "Ridge_Full_Text_Tab", "MLP_Quantile",
    ]
    short_labels = ["TabICLv2\n(clean)", "CB_d5", "CB_d7", "LGBM\nHuber", "LGBM\nRMSE", "XGB\nRMSE", "Extra\nTrees", "Ridge\nTF-IDF", "MLP"]
    err_mat = pd.DataFrame({s: (data[m] - y_dev) / y_dev for m, s in zip(key_models, short_labels)})
    corr = err_mat.corr()

    ax = axes[1]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r", vmin=0.82, vmax=1.0, square=True, ax=ax, cbar_kws={"label": "Error Correlation"})
    ax.set_title("B. Percentage-Error Correlation Matrix (Why TabICLv2 + GBDT Synergize!)")

    fig.suptitle("Figure 4: Model Family Performance & Cross-Paradigm Error Diversity", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "04_model_leaderboard_and_diversity.png")
    plt.close(fig)


def fig05_residuals_and_error_diagnostics(holdout_df: pd.DataFrame):
    hv = np.load(CACHE_DIR / "holdout_verification_v3.npz")
    y_hold = hv["y_hold"]
    P_hold = hv["P_hold"]
    w = hv["w"]
    c = float(hv["c"])
    pred_hold = c * np.exp(np.log(np.maximum(P_hold, 1.0)) @ w)

    pct_err = (pred_hold - y_hold) / y_hold * 100.0
    abs_pct_err = np.abs(pct_err)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # A: Predicted vs Actual on Locked Holdout
    ax = axes[0, 0]
    for own, col, alpha in [("Osobní", "#3182ce", 0.45), ("Družstevní", "#e53e3e", 0.85)]:
        m = (holdout_df["ownership"] == own).values
        ax.scatter(y_hold[m] / 1e6, pred_hold[m] / 1e6, s=22, alpha=alpha, color=col, label=f"{own} (n={m.sum()}, MAPE={abs_pct_err[m].mean():.2f}%)")
    lims = [2.5, 25.5]
    ax.plot(lims, lims, "k-", lw=1.4, label="Perfect (y = x)")
    ax.plot(lims, [l * 1.15 for l in lims], "k--", lw=0.8, alpha=0.5, label="±15% band")
    ax.plot(lims, [l * 0.85 for l in lims], "k--", lw=0.8, alpha=0.5)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"A. Locked Holdout Predicted vs. Actual (MAPE = {mape(y_hold, pred_hold):.3f}%)")
    ax.set_xlabel("Actual Price (Million CZK)")
    ax.set_ylabel("Predicted Price (Million CZK)")
    ax.legend(fontsize=8.5)

    # B: Signed percentage error histogram
    ax = axes[0, 1]
    clipped = np.clip(pct_err, -40, 40)
    sns.histplot(clipped, bins=45, kde=True, color="#4a5568", ax=ax)
    ax.axvline(0, color="black", lw=1.2)
    ax.axvline(np.median(pct_err), color="#e53e3e", ls="--", lw=1.5, label=f"Median signed err: {np.median(pct_err):+.2f}%")
    ax.set_title("B. Signed % Error Distribution on Locked Holdout (Clipped ±40%)")
    ax.set_xlabel("(Predicted - Actual) / Actual (%)")
    ax.legend()

    # C: MAPE by Ownership × Condition regime
    ax = axes[1, 0]
    seg = holdout_df[["ownership", "condition"]].copy()
    seg["ape"] = abs_pct_err
    seg["regime"] = seg["ownership"] + " | " + seg["condition"]
    reg_stats = seg.groupby("regime")["ape"].agg(["mean", "count"])
    reg_stats = reg_stats[reg_stats["count"] >= 8].sort_values("mean")
    colors = ["#e53e3e" if "Družstevní" in r else "#3182ce" for r in reg_stats.index]
    bars = ax.barh([f"{r} (n={int(c)})" for r, c in zip(reg_stats.index, reg_stats["count"])], reg_stats["mean"], color=colors, alpha=0.85)
    ax.axvline(abs_pct_err.mean(), color="black", ls="--", lw=1.2, label=f"Overall Holdout: {abs_pct_err.mean():.2f}%")
    for bar, v in zip(bars, reg_stats["mean"]):
        ax.text(v + 0.15, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5)
    ax.set_title("C. Holdout MAPE by Ownership × Condition Segment")
    ax.set_xlabel("Segment MAPE (%)")
    ax.legend()

    # D: MAPE by Price Quintile
    ax = axes[1, 1]
    q_bins = pd.qcut(y_hold / 1e6, q=5)
    q_df = pd.DataFrame({"price_bin": q_bins, "ape": abs_pct_err, "signed": pct_err})
    q_stats = q_df.groupby("price_bin", observed=False)["ape"].mean()
    q_bias = q_df.groupby("price_bin", observed=False)["signed"].median()
    x_labels = [f"{iv.left:.1f}–{iv.right:.1f}M" for iv in q_stats.index]
    bars = ax.bar(x_labels, q_stats.values, color="#38a169", alpha=0.82)
    for bar, m_val, b_val in zip(bars, q_stats.values, q_bias.values):
        ax.text(bar.get_x() + bar.get_width() / 2, m_val + 0.15, f"{m_val:.2f}%\n(bias {b_val:+.1f}%)",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(q_stats.values) * 1.25)
    ax.set_title("D. Holdout MAPE & Median Bias Across Price Quintiles")
    ax.set_xlabel("Actual Price Range (Million CZK)")
    ax.set_ylabel("MAPE (%)")

    fig.suptitle("Figure 5: Critical Error Diagnostics on Locked Holdout Set (750 Untouched Apartments)", fontsize=13, fontweight="bold", y=1.01)
    fig.savefig(FIG_DIR / "05_residuals_and_error_diagnostics.png")
    plt.close(fig)


def fig06_progression_and_submission_check(labeled_df: pd.DataFrame):
    sub_df = pd.read_csv(ROOT_DIR / "submission.csv")
    test_raw = load_submission_data()

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))

    # A: Iteration progression chart
    stages = [
        "0. Baseline\nLGBM RMSE",
        "1. log(ppm2)\nL1/MAE",
        "2. RichFeats\nv1 (CB)",
        "3. RichFeats\nV2 (CB)",
        "4. Smooth\nCB d7",
        "5. GBDT+Ridge\nEnsemble",
        "6. TabICLv2\nClean",
        "7. Multi-Par\nEnsemble",
        "8. +V3 Feats\nNested CV",
        "9. Locked\nHoldout",
    ]
    vals = [10.692, 10.118, 8.926, 8.686, 8.653, 8.524, 8.504, 8.205, 8.186, 7.940]

    ax = axes[0]
    ax.plot(range(len(stages)), vals, marker="o", lw=2.5, markersize=8, color="#2b6cb0")
    ax.axhline(8.84, color="#dd6b20", ls="--", lw=1.4, label="Colleague's Best Single-Split TabPFN (8.84%)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.09, f"{v:.2f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, rotation=28, ha="right", fontsize=8)
    ax.set_ylim(7.6, 11.15)
    ax.set_ylabel("MAPE (%)")
    ax.set_title("A. End-to-End MAPE Progression (-2.75% Total Reduction)")
    ax.legend(loc="upper right", fontsize=8.5)

    # B: Train vs Final Submission Price/m² Distribution Sanity Check
    ax = axes[1]
    train_ppm2 = (labeled_df["price"] / labeled_df["area"]) / 1000.0
    sub_ppm2 = (sub_df["price"] / test_raw["area"]) / 1000.0
    sns.kdeplot(train_ppm2, fill=True, alpha=0.35, color="#3182ce", lw=2, label=f"Train Actual (n=5,000, med={train_ppm2.median():.1f}k)", ax=ax)
    sns.kdeplot(sub_ppm2, fill=True, alpha=0.35, color="#e53e3e", lw=2, label=f"Submission Pred (n=1,020, med={sub_ppm2.median():.1f}k)", ax=ax)
    ax.set_xlim(40, 320)
    ax.set_title("B. Train Actual vs. Final Submission Predicted Price/m²")
    ax.set_xlabel("Price / m² (k CZK)")
    ax.legend()

    fig.suptitle("Figure 6: Iterative MAPE Progression & Final Submission Sanity Check", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(FIG_DIR / "06_progression_and_submission_check.png")
    plt.close(fig)


def main():
    labeled_df = load_labeled_data()
    dev_df, holdout_df = make_dev_holdout_split(labeled_df)

    print("Generating Figure 1: Target & distributions...", flush=True)
    fig01_target_and_distributions(dev_df)
    print("Generating Figure 2: Prague spatial & temporal...", flush=True)
    fig02_prague_spatial_and_temporal(dev_df)
    print("Generating Figure 3: Czech text signals & feature importances...", flush=True)
    fig03_text_signals_and_features(dev_df)
    print("Generating Figure 4: Model leaderboard & error diversity...", flush=True)
    fig04_model_leaderboard_and_diversity()
    print("Generating Figure 5: Locked holdout residual & segment diagnostics...", flush=True)
    fig05_residuals_and_error_diagnostics(holdout_df)
    print("Generating Figure 6: Progression & submission sanity check...", flush=True)
    fig06_progression_and_submission_check(labeled_df)
    print(f"All 6 figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
