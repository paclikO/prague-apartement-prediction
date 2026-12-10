"""Leak-free Feature Engineering & Kernel Construction specifically tailored for
OLS, Ridge (L2), Lasso (L1), ElasticNet, Huber/L1-loss Linear, KernelRidge, and SVR.

All transformers (medians, winsorization quantiles, scalers, OHE, B-splines,
spatial RBF knots, top-K pairwise interaction selectors, feature weights, and
TF-IDF vectorizers) are fit STRICTLY on the training fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)

SPLINE_COLS = [
    "area_log",
    "dist_old_town_km",
    "floor_ratio",
    "total_floors",
    "balcony_log",
    "first_seen_day",
    "days_on_market_log",
    "condition_ord",
    "knn_wmean_k15",
    "oof_tfidf_word_a1",
    "poi_mean_dist_log",
    "area_per_room",
]

OHE_CAT_COLS = [
    "cat_district",
    "cat_neighborhood",
    "cat_elevator",
]


def add_domain_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic domain-specific interactions & anchor differences
    tailored for linear and kernel models (zero target leakage).
    """
    inter = pd.DataFrame(index=df.index)

    def g(col: str, default: float = 0.0) -> np.ndarray:
        if col in df.columns:
            v = df[col].values.astype(np.float64)
            return np.where(np.isfinite(v), v, default)
        return np.full(len(df), default, dtype=np.float64)

    area_log = g("area_log")
    area_inv = g("area_inv")
    dist_log = g("dist_old_town_log")
    cond = g("condition_ord")
    druz = g("is_druzstevni")
    panel = g("is_panel")
    brick = g("is_brick")
    novo = g("kw_novostavba")
    kk = g("is_kk")
    n_rooms = g("n_rooms")
    balc_log = g("balcony_log")
    terrace = g("has_large_terrace")
    parking = g("has_parking")
    fl_ratio = g("floor_ratio")
    tot_fl = g("total_floors")
    top_fl = g("is_top_floor")
    low_fl = g("is_low_floor")
    elev_y = g("elevator_yes")
    elev_n = g("elevator_no")
    fs_day = g("first_seen_day")
    dom_log = g("days_on_market_log")

    knn15 = g("knn_wmean_k15")
    knn3 = g("knn_wmean_k3")
    knn60 = g("knn_wmean_k60")
    knn_std = g("knn_std_k15")
    same_bldg = g("same_bldg_log_ppm2")
    nn1_y = g("nn1_log_ppm2")
    nn1_d = g("nn1_dist_m")
    nn1_d_log = g("nn1_dist_log")
    knn_own = g("knn_same_ownership")
    knn_const = g("knn_same_construction")
    knn_oc = g("knn_same_own_cond")
    te_neigh = g("te_neighborhood")
    txt_a1 = g("oof_tfidf_word_a1")
    txt_nn1_sim = g("text_nn1_sim")
    txt_nn1_y = g("text_nn1_log_ppm2")
    txt_k3 = g("text_knn_wmean_k3")
    anuita_log = g("text_anuita_log")
    anuita_m2 = g("text_anuita_per_m2")
    splacena = g("kw_splacena_anuita")
    prevod_ov = g("kw_prevod_ov")

    # 1. Reliability-weighted spatial & text anchor differences
    inter["diff_same_bldg_k15"] = same_bldg - knn15
    inter["wdiff_same_bldg_close"] = (same_bldg - knn15) / (1.0 + nn1_d_log)
    inter["wdiff_nn1_close"] = (nn1_y - knn15) * np.exp(-nn1_d / 200.0)
    inter["diff_knn_k3_k60"] = knn3 - knn60
    inter["diff_knn_own_k15"] = knn_own - knn15
    inter["diff_knn_const_k15"] = knn_const - knn15
    inter["diff_knn_oc_k15"] = knn_oc - knn15
    inter["wdiff_txt_nn1_sim"] = txt_nn1_sim * (txt_nn1_y - knn15)
    inter["diff_txt_k3_k15"] = txt_k3 - knn15
    inter["diff_txt_te_neigh"] = txt_a1 - te_neigh
    inter["inter_knn15_std"] = (knn15 - np.median(knn15)) * knn_std

    # 2. Area x Quality / Ownership / Construction / Location
    inter["inter_area_cond"] = area_log * cond
    inter["inter_area_druz"] = area_log * druz
    inter["inter_area_panel"] = area_log * panel
    inter["inter_area_brick"] = area_log * brick
    inter["inter_area_dist"] = area_log * dist_log
    inter["inter_area_novo"] = area_log * novo
    inter["inter_area_kk"] = area_log * kk
    inter["inter_area_rooms"] = area_log * n_rooms
    inter["inter_area_balc"] = area_log * balc_log
    inter["inter_area_knn15"] = area_log * knn15
    inter["inter_area_parking"] = area_log * parking
    inter["inter_areainv_cond"] = area_inv * cond
    inter["inter_areainv_druz"] = area_inv * druz
    inter["inter_areainv_dist"] = area_inv * dist_log

    # 3. Condition x Ownership / Construction / Location / Floor
    inter["inter_cond_druz"] = cond * druz
    inter["inter_cond_panel"] = cond * panel
    inter["inter_cond_brick"] = cond * brick
    inter["inter_cond_dist"] = cond * dist_log
    inter["inter_cond_lowfl"] = cond * low_fl
    inter["inter_cond_topfl"] = cond * top_fl
    inter["inter_cond_novo"] = cond * novo
    inter["inter_cond_knn15"] = cond * knn15

    # 4. Cooperative (Druzstevni) & Anuita interactions
    inter["inter_druz_anuita_log"] = druz * anuita_log
    inter["inter_druz_anuita_m2"] = druz * anuita_m2
    inter["inter_druz_splacena"] = druz * splacena
    inter["inter_druz_prevod"] = druz * prevod_ov
    inter["inter_druz_novo"] = druz * novo
    inter["inter_druz_dist"] = druz * dist_log
    inter["inter_druz_knn_oc"] = druz * knn_oc

    # 5. Floor x Elevator / Building / Terrace
    inter["inter_flratio_elev_y"] = fl_ratio * elev_y
    inter["inter_flratio_elev_n"] = fl_ratio * elev_n
    inter["inter_flratio_totfl"] = fl_ratio * tot_fl
    inter["inter_flratio_panel"] = fl_ratio * panel
    inter["inter_flratio_brick"] = fl_ratio * brick
    inter["inter_topfl_balc"] = top_fl * balc_log
    inter["inter_topfl_terrace"] = top_fl * terrace
    inter["inter_topfl_novo"] = top_fl * novo
    inter["inter_topfl_elev_y"] = top_fl * elev_y
    inter["inter_lowfl_dist"] = low_fl * dist_log
    inter["inter_lowfl_panel"] = low_fl * panel

    # 6. Balcony / Terrace x Location / New-build
    inter["inter_balc_dist"] = balc_log * dist_log
    inter["inter_balc_novo"] = balc_log * novo

    # 7. Market dynamics (time x segment)
    inter["inter_fs_novo"] = fs_day * novo
    inter["inter_fs_druz"] = fs_day * druz
    inter["inter_fs_dist"] = fs_day * dist_log
    inter["inter_fs_dom"] = fs_day * dom_log
    inter["inter_dom_druz"] = dom_log * druz
    inter["inter_dom_area"] = dom_log * area_log

    return inter


class LinearKernelFeatureBuilder:
    """Strictly leak-free feature builder for OLS, L1/L2/ElasticNet, Huber,
    KernelRidge, and SVR.
    """

    def __init__(
        self,
        winsor_pct: float = 0.5,
        use_ohe: bool = True,
        ohe_min_freq: int = 15,
        use_splines: bool = True,
        spline_knots: int = 5,
        spline_degree: int = 2,
        use_spatial_rbf: bool = True,
        n_spatial_knots: int = 25,
        use_domain_inter: bool = True,
        poly_top_k: int = 0,
        random_state: int = 42,
    ):
        self.winsor_pct = winsor_pct
        self.use_ohe = use_ohe
        self.ohe_min_freq = ohe_min_freq
        self.use_splines = use_splines
        self.spline_knots = spline_knots
        self.spline_degree = spline_degree
        self.use_spatial_rbf = use_spatial_rbf
        self.n_spatial_knots = n_spatial_knots
        self.use_domain_inter = use_domain_inter
        self.poly_top_k = poly_top_k
        self.random_state = random_state

    def _clean_num(self, df: pd.DataFrame) -> pd.DataFrame:
        # Drop kmeans_15 from numeric (it's a categorical cluster ID)
        cols = [c for c in df.columns if c != "kmeans_15"]
        out = df[cols].copy().astype(np.float64)
        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    def _compute_spatial_rbf(self, coords: np.ndarray) -> np.ndarray:
        # coords: (N, 2) in standardized lat/lon
        d2 = cdist(coords, self.spatial_centers_, metric="sqeuclidean")
        rbf_local = np.exp(-d2 / (2.0 * self.spatial_sigma_local_ ** 2))
        rbf_broad = np.exp(-d2 / (2.0 * self.spatial_sigma_broad_ ** 2))
        return np.hstack([rbf_local, rbf_broad])

    def fit_transform(
        self,
        X_num_df: pd.DataFrame,
        X_cat_df: pd.DataFrame,
        y_log: np.ndarray,
    ) -> np.ndarray:
        num_df = self._clean_num(X_num_df)
        self.base_cols_ = list(num_df.columns)

        # Optionally add domain interactions
        if self.use_domain_inter:
            inter_df = add_domain_interactions(num_df)
            self.inter_cols_ = list(inter_df.columns)
            full_num_df = pd.concat([num_df, inter_df], axis=1)
        else:
            self.inter_cols_ = []
            full_num_df = num_df

        X_raw = full_num_df.values
        # Median impute
        self.medians_ = np.nanmedian(X_raw, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        X_imp = np.where(np.isnan(X_raw), self.medians_, X_raw)

        # Winsorize continuous columns (>2 unique values)
        n_uniq = np.array([len(np.unique(X_imp[:, j])) for j in range(X_imp.shape[1])])
        self.cont_mask_ = n_uniq > 2
        if self.winsor_pct > 0.0:
            self.win_lo_ = np.percentile(X_imp, self.winsor_pct, axis=0)
            self.win_hi_ = np.percentile(X_imp, 100.0 - self.winsor_pct, axis=0)
            X_imp[:, self.cont_mask_] = np.clip(
                X_imp[:, self.cont_mask_],
                self.win_lo_[self.cont_mask_],
                self.win_hi_[self.cont_mask_],
            )
        else:
            self.win_lo_, self.win_hi_ = None, None

        self.vt_base_ = VarianceThreshold(threshold=1e-10)
        X_base = self.vt_base_.fit_transform(X_imp)
        self.sc_base_ = StandardScaler()
        X_base_s = self.sc_base_.fit_transform(X_base)

        blocks = [X_base_s]
        block_names = ["base"]

        # B-Splines on key continuous drivers
        if self.use_splines:
            self.spline_cols_ = [c for c in SPLINE_COLS if c in full_num_df.columns]
            sp_raw = full_num_df[self.spline_cols_].values
            self.sp_med_ = np.nanmedian(sp_raw, axis=0)
            sp_imp = np.where(np.isnan(sp_raw), self.sp_med_, sp_raw)
            self.sp_lo_ = np.percentile(sp_imp, 0.5, axis=0)
            self.sp_hi_ = np.percentile(sp_imp, 99.5, axis=0)
            sp_imp = np.clip(sp_imp, self.sp_lo_, self.sp_hi_)
            self.spline_ = SplineTransformer(
                n_knots=self.spline_knots,
                degree=self.spline_degree,
                include_bias=False,
                extrapolation="linear",
            )
            X_sp = self.spline_.fit_transform(sp_imp)
            self.sc_sp_ = StandardScaler()
            blocks.append(self.sc_sp_.fit_transform(X_sp))
            block_names.append("splines")

        # 2D Spatial RBF basis
        if self.use_spatial_rbf:
            coords = X_num_df[["gps_lat", "gps_lon"]].values.astype(np.float64)
            self.sc_geo_ = StandardScaler()
            coords_s = self.sc_geo_.fit_transform(coords)
            km = KMeans(
                n_clusters=self.n_spatial_knots,
                random_state=self.random_state,
                n_init=10,
            ).fit(coords_s)
            self.spatial_centers_ = km.cluster_centers_
            # Pairwise distance median sets natural bandwidth
            center_d = cdist(self.spatial_centers_, self.spatial_centers_)
            med_d = float(np.median(center_d[center_d > 0]))
            self.spatial_sigma_local_ = med_d * 0.45
            self.spatial_sigma_broad_ = med_d * 1.25
            X_rbf = self._compute_spatial_rbf(coords_s)
            self.sc_rbf_ = StandardScaler()
            blocks.append(self.sc_rbf_.fit_transform(X_rbf))
            block_names.append("spatial_rbf")

        # One-Hot Encoding for categoricals + kmeans_15
        if self.use_ohe:
            cat_in = X_cat_df[OHE_CAT_COLS].copy().astype(str)
            if "kmeans_15" in X_num_df.columns:
                cat_in["kmeans_15"] = X_num_df["kmeans_15"].astype(int).astype(str).values
            self.ohe_ = OneHotEncoder(
                min_frequency=self.ohe_min_freq,
                handle_unknown="infrequent_if_exist",
                sparse_output=False,
            )
            X_ohe = self.ohe_.fit_transform(cat_in)
            self.sc_ohe_ = StandardScaler()
            blocks.append(self.sc_ohe_.fit_transform(X_ohe))
            block_names.append("ohe")

        # Data-driven pairwise interactions on top-K features selected strictly on train fold
        if self.poly_top_k > 0:
            # Rank base features by fold-internal Ridge + correlation signal
            y_c = y_log - np.mean(y_log)
            r_tmp = Ridge(alpha=200.0).fit(X_base_s, y_c)
            corr = np.abs(np.corrcoef(X_base_s.T, y_c)[:-1, -1])
            corr = np.where(np.isfinite(corr), corr, 0.0)
            score = np.abs(r_tmp.coef_) / (np.max(np.abs(r_tmp.coef_)) + 1e-8) + 0.5 * corr
            k_eff = min(self.poly_top_k, X_base_s.shape[1])
            self.poly_idx_ = np.argsort(score)[-k_eff:]
            self.poly_ = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
            X_poly = self.poly_.fit_transform(X_base_s[:, self.poly_idx_])
            # Keep only interaction columns (drop the original k_eff linear terms)
            X_poly_inter = X_poly[:, k_eff:]
            self.vt_poly_ = VarianceThreshold(threshold=1e-10)
            X_poly_inter = self.vt_poly_.fit_transform(X_poly_inter)
            self.sc_poly_ = StandardScaler()
            blocks.append(np.clip(self.sc_poly_.fit_transform(X_poly_inter), -8.0, 8.0))
            block_names.append("poly_inter")

        self.block_names_ = block_names
        self.block_slices_ = {}
        offset = 0
        for name, b in zip(block_names, blocks):
            self.block_slices_[name] = slice(offset, offset + b.shape[1])
            offset += b.shape[1]

        return np.hstack(blocks)

    def transform(self, X_num_df: pd.DataFrame, X_cat_df: pd.DataFrame) -> np.ndarray:
        num_df = self._clean_num(X_num_df)[self.base_cols_]
        if self.use_domain_inter:
            inter_df = add_domain_interactions(num_df)
            full_num_df = pd.concat([num_df, inter_df], axis=1)
        else:
            full_num_df = num_df

        X_raw = full_num_df.values
        X_imp = np.where(np.isnan(X_raw), self.medians_, X_raw)
        if self.win_lo_ is not None:
            X_imp[:, self.cont_mask_] = np.clip(
                X_imp[:, self.cont_mask_],
                self.win_lo_[self.cont_mask_],
                self.win_hi_[self.cont_mask_],
            )
        X_base = self.vt_base_.transform(X_imp)
        X_base_s = self.sc_base_.transform(X_base)

        blocks = [X_base_s]

        if self.use_splines:
            sp_raw = full_num_df[self.spline_cols_].values
            sp_imp = np.where(np.isnan(sp_raw), self.sp_med_, sp_raw)
            sp_imp = np.clip(sp_imp, self.sp_lo_, self.sp_hi_)
            X_sp = self.spline_.transform(sp_imp)
            blocks.append(self.sc_sp_.transform(X_sp))

        if self.use_spatial_rbf:
            coords = X_num_df[["gps_lat", "gps_lon"]].values.astype(np.float64)
            coords_s = self.sc_geo_.transform(coords)
            X_rbf = self._compute_spatial_rbf(coords_s)
            blocks.append(self.sc_rbf_.transform(X_rbf))

        if self.use_ohe:
            cat_in = X_cat_df[OHE_CAT_COLS].copy().astype(str)
            if "kmeans_15" in X_num_df.columns:
                cat_in["kmeans_15"] = X_num_df["kmeans_15"].astype(int).astype(str).values
            X_ohe = self.ohe_.transform(cat_in)
            blocks.append(self.sc_ohe_.transform(X_ohe))

        if self.poly_top_k > 0:
            k_eff = len(self.poly_idx_)
            X_poly = self.poly_.transform(X_base_s[:, self.poly_idx_])
            X_poly_inter = self.vt_poly_.transform(X_poly[:, k_eff:])
            blocks.append(np.clip(self.sc_poly_.transform(X_poly_inter), -8.0, 8.0))

        return np.hstack(blocks)


def compute_feature_weights(
    X_tr: np.ndarray,
    y_tr_c: np.ndarray,
    method: str = "ridge_corr",
    power: float = 0.5,
    floor: float = 0.05,
    alpha: float = 100.0,
) -> np.ndarray:
    """Learn strictly fold-internal feature importance weights for ARD-style
    weighted Laplacian / RBF / Matérn kernels.
    """
    if method == "uniform":
        return np.ones(X_tr.shape[1], dtype=np.float64)

    r = Ridge(alpha=alpha).fit(X_tr, y_tr_c)
    w_ridge = np.abs(r.coef_)
    w_ridge = w_ridge / (np.mean(w_ridge) + 1e-12)

    if method == "ridge":
        raw = w_ridge
    elif method == "corr":
        corr = np.abs(np.corrcoef(X_tr.T, y_tr_c)[:-1, -1])
        corr = np.where(np.isfinite(corr), corr, 0.0)
        raw = corr / (np.mean(corr) + 1e-12)
    elif method == "ridge_corr":
        corr = np.abs(np.corrcoef(X_tr.T, y_tr_c)[:-1, -1])
        corr = np.where(np.isfinite(corr), corr, 0.0)
        corr = corr / (np.mean(corr) + 1e-12)
        raw = 0.65 * w_ridge + 0.35 * corr
    elif method == "lasso_ridge":
        las = Lasso(alpha=1.5e-3, max_iter=4000).fit(X_tr, y_tr_c)
        w_las = np.abs(las.coef_)
        w_las = w_las / (np.mean(w_las) + 1e-12)
        raw = 0.5 * w_ridge + 0.5 * w_las
    else:
        raise ValueError(method)

    w = np.power(raw + floor, power)
    w = w / np.mean(w)
    return w


def select_collinearity_pruned_cols(
    X_tr: np.ndarray,
    y_tr_c: np.ndarray,
    max_corr: float = 0.95,
    top_k: int = 80,
) -> np.ndarray:
    """Strictly fold-internal greedy collinearity pruning + relevance selection
    so pure OLS (LinearRegression) is full-rank and low-variance.
    """
    # Rank by Ridge + marginal correlation
    r = Ridge(alpha=150.0).fit(X_tr, y_tr_c)
    corr_y = np.abs(np.corrcoef(X_tr.T, y_tr_c)[:-1, -1])
    corr_y = np.where(np.isfinite(corr_y), corr_y, 0.0)
    score = np.abs(r.coef_) / (np.max(np.abs(r.coef_)) + 1e-12) + 0.4 * corr_y
    order = np.argsort(score)[::-1]

    selected = []
    for idx in order:
        if len(selected) >= top_k:
            break
        if not selected:
            selected.append(int(idx))
            continue
        # Check max abs correlation with already selected features
        c_vec = np.abs(X_tr[:, selected].T @ X_tr[:, idx]) / len(X_tr)
        if np.max(c_vec) < max_corr:
            selected.append(int(idx))
    return np.array(selected, dtype=int)


def weighted_laplacian_kernel(X1: np.ndarray, X2: np.ndarray, weights: np.ndarray, gamma: float) -> np.ndarray:
    """K(x, x') = exp(-gamma * sum_j w_j |x_j - x'_j|)."""
    # Scale columns by weights once, then cityblock distance
    X1w = X1 * weights[None, :]
    X2w = X2 * weights[None, :]
    d1 = cdist(X1w, X2w, metric="cityblock")
    return np.exp(-gamma * d1)


def weighted_rbf_kernel(X1: np.ndarray, X2: np.ndarray, weights: np.ndarray, gamma: float) -> np.ndarray:
    """K(x, x') = exp(-gamma * sum_j w_j (x_j - x'_j)^2)."""
    sqw = np.sqrt(weights)[None, :]
    d2 = cdist(X1 * sqw, X2 * sqw, metric="sqeuclidean")
    return np.exp(-gamma * d2)


def weighted_matern32_kernel(X1: np.ndarray, X2: np.ndarray, weights: np.ndarray, length_scale: float) -> np.ndarray:
    """Matérn nu=3/2 kernel with feature weights."""
    sqw = np.sqrt(weights)[None, :]
    d = cdist(X1 * sqw, X2 * sqw, metric="euclidean")
    s = np.sqrt(3.0) * d / max(length_scale, 1e-6)
    return (1.0 + s) * np.exp(-s)
