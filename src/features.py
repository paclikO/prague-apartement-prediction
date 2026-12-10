"""Leak-free feature engineering pipelines for Prague apartment price prediction.

Includes:
- BaselineFeatureBuilder: clean, leak-free version of colleague's tabular features.
- RichFeatureBuilderV2: full domain + spatial kNN + same-building match + TF-IDF cosine kNN
  + numeric anuita extraction + OOF target encoding + OOF Ridge/Huber text models + SVD.
"""
import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree, NearestNeighbors

EARTH_RADIUS_KM = 6371.0

POI_NEAREST_COLS = [
    "poi_doctors_nearest",
    "poi_restaurant_nearest",
    "poi_grocery_nearest",
    "poi_school_kindergarten_nearest",
    "poi_leisure_time_nearest",
    "poi_transport_nearest",
]

CAT_COLS = ["construction", "condition", "ownership", "layout"]
NATIVE_CAT_COLS = [
    "cat_street",
    "cat_district",
    "cat_neighborhood",
    "cat_layout",
    "cat_construction",
    "cat_condition",
    "cat_ownership",
    "cat_elevator",
]

CONDITION_ORDER = {
    "Velmi špatný": 0.0,
    "Špatný": 1.0,
    "Před rekonstrukcí": 2.0,
    "Průměrný": 3.0,
    "Dobrý": 4.0,
    "Velmi dobrý": 5.0,
    "Po rekonstrukci": 6.0,
    "Nový": 7.0,
}

LANDMARKS = {
    "old_town": (50.0875, 14.4213),
    "wenceslas": (50.0813, 14.4275),
    "andel": (50.0714, 14.4039),
    "karlin": (50.0933, 14.4480),
    "vinohrady": (50.0755, 14.4420),
    "dejvice": (50.1003, 14.3927),
    "vysehrad": (50.0644, 14.4178),
    "letna": (50.0998, 14.4240),
}

TEXT_PATTERNS = [
    ("kw_anuita", r"anuit"),
    ("kw_druzstevni", r"družstev|členský vklad|odstupné"),
    ("kw_podil", r"spoluvlastn|ideáln\w+\s+podíl|podíl\s+\d/\d|polovin\w*\s+bytu"),
    ("kw_vecne_bremeno", r"věcné břemeno|dožití|doživotn"),
    ("kw_drazba_aukce", r"dražb|aukc|exekuc|insolven"),
    ("kw_nebytovy", r"nebytov|ateliér|atelier|ubytovac"),
    ("kw_novostavba", r"novostavb|developersk|rezidenc|kolaudac|projektu"),
    ("kw_luxusni", r"luxusn|nadstandard|penthouse|designov|prémiov"),
    ("kw_klimatizace", r"klimatizac"),
    ("kw_rekuperace", r"rekuperac"),
    ("kw_podlahove_topeni", r"podlahov\w+\s+(?:vytápěn|topen)"),
    ("kw_recepce", r"recepc|ostraha|24/7|non-stop"),
    ("kw_terasa", r"teras"),
    ("kw_lodzie", r"lodži"),
    ("kw_predzahradka", r"předzahrádk|zahrádk"),
    ("kw_garaz", r"garáž|parkovací stání|parkovací místo"),
    ("kw_metro", r"\bmetr[aoeu]"),
    ("kw_po_rek", r"po\s+(?:kompletní\s+|celkové\s+)?rekonstrukci|zrekonstruovan"),
    ("kw_pred_rek", r"před rekonstrukcí|k rekonstrukci|původním stavu|původní stav"),
    ("kw_premium_proj", r"v tower|central park|marina|docks|smíchov city|tulipa|hagibor|modřanský|vanguard|port karolína"),
    ("kw_vybaveny", r"vybaven|zařízen|nábytkem"),
    ("kw_investice", r"pronajat|nájemník|investičn"),
    ("kw_mezonet", r"mezonet|podkrov|půdní"),
    ("kw_vyhled", r"výhled"),
    ("kw_penb_ab", r"(?:třída|penb|energetická\s+náročnost)\s*[:\-]?\s*[ab]\b"),
    ("kw_penb_g", r"(?:třída|penb|skupina)\s*[:\-]?\s*g\b"),
    ("kw_bez_provize", r"bez provize|přímý vlastník|přímý majitel|rk.*nevolat"),
    ("kw_splacena_anuita", r"splacen\w+\s+anuit|anuita\s+(?:je\s+)?(?:zcela\s+)?splacen|nulov\w+\s+anuit|anuita\s*[:\-]?\s*0"),
    ("kw_nesplacena_anuita", r"nesplacen\w+\s+anuit|zbývajíc\w+\s+anuit|doplat\w+\s+anuit|anuita\s+(?:činí|ve výši|je\s+\d)"),
    ("kw_prevod_ov", r"převod\w*\s+do\s+osobního|převést\s+do\s+osobního"),
    ("kw_vytah_text", r"výtah"),
    ("kw_sklep_text", r"sklep"),
    ("kw_balkon_text", r"balk[oó]n"),
    ("kw_klima_or_reku", r"klimatizac|rekuperac"),
    ("kw_cihla_text", r"cihlov|činžovn|secesn|historick"),
    ("kw_panel_text", r"panelov"),
    ("kw_postoupeni", r"postoupen[ií]|odkup\w*\s+smlouv|převedení\s+rezervac"),
    ("kw_dubaj_foreign", r"dubaj|emiráty|španělsk|chorvatsk|zahranič"),
    ("kw_podil_fraction", r"\b\d+/\d{2,5}\b|ideáln\w+\s+podíl|spoluvlastnick\w+\s+podíl"),
]

# Regex to extract numeric anuita amount in CZK from Czech text
ANUITA_AMT_RE = re.compile(
    r"anuit\w*[^0-9]{0,30}?(\d[\d\s.,]{0,11})\s*(mil\.?|milion\w*|tis\.?|tisíc\w*|kč|czk)",
    re.IGNORECASE,
)


def extract_anuita_czk(text: str) -> float:
    """Best-effort extraction of remaining anuita in CZK from advert text."""
    if not text or "anuit" not in text.lower():
        return 0.0
    if re.search(r"splacen\w+\s+anuit|anuita\s+(?:je\s+)?(?:zcela\s+)?splacen|nulov\w+\s+anuit", text.lower()):
        return 0.0
    m = ANUITA_AMT_RE.search(text)
    if not m:
        return 0.0
    num_str = m.group(1).replace(" ", "").replace("\xa0", "")
    unit = m.group(2).lower()
    try:
        if "mil" in unit:
            val = float(num_str.replace(",", ".")) * 1_000_000.0
        elif "tis" in unit:
            val = float(num_str.replace(",", ".")) * 1_000.0
        else:
            # Plain CZK: remove thousands separators (dots or spaces), handle decimal comma
            if "," in num_str:
                num_str = num_str.split(",")[0]
            val = float(num_str.replace(".", ""))
        if 50_000.0 <= val <= 20_000_000.0:
            return val
    except ValueError:
        pass
    return 0.0


def parse_address_series(addr_series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    streets, districts, neighborhoods = [], [], []
    for addr in addr_series.fillna("").astype(str):
        parts = [p.strip() for p in addr.split(",")]
        street = parts[0] if len(parts) > 1 else "UNKNOWN"
        rest = parts[-1]
        m_dist = re.search(r"Praha\s+(\d+)", rest)
        district = f"Praha_{m_dist.group(1)}" if m_dist else "Praha_0"
        m_neigh = re.search(r"-\s*(.+)$", rest)
        neighborhood = m_neigh.group(1).strip() if m_neigh else "UNKNOWN"
        streets.append(street)
        districts.append(district)
        neighborhoods.append(neighborhood)
    return (
        pd.Series(streets, index=addr_series.index),
        pd.Series(districts, index=addr_series.index),
        pd.Series(neighborhoods, index=addr_series.index),
    )


def parse_layout_features(layout_series: pd.Series) -> pd.DataFrame:
    n_rooms, is_kk, is_atyp = [], [], []
    for val in layout_series.fillna("").astype(str):
        m = re.match(r"(\d+)", val)
        n_rooms.append(float(m.group(1)) if m else 2.0)
        is_kk.append(1.0 if "kk" in val.lower() else 0.0)
        is_atyp.append(1.0 if ("atyp" in val.lower() or "6+" in val.lower()) else 0.0)
    return pd.DataFrame(
        {"n_rooms": n_rooms, "is_kk": is_kk, "is_atyp_or_large": is_atyp},
        index=layout_series.index,
    )


def extract_text_regex_features(df: pd.DataFrame) -> pd.DataFrame:
    text_raw = df["text"].fillna("").astype(str)
    text_lower = text_raw.str.lower()

    feats = pd.DataFrame(index=df.index)
    feats["text_len"] = text_raw.str.len().astype(float)
    feats["text_len_log"] = np.log1p(feats["text_len"])
    feats["text_words"] = text_raw.str.split().str.len().astype(float)
    feats["text_digits"] = text_raw.str.count(r"\d").astype(float)
    feats["text_upper_ratio"] = (
        text_raw.str.count(r"[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]") / np.maximum(feats["text_len"], 1.0)
    )
    feats["text_newlines"] = text_raw.str.count(r"\n").astype(float)

    for col_name, pattern in TEXT_PATTERNS:
        feats[col_name] = text_lower.str.contains(pattern, regex=True).astype(float)

    # Extract latest 4-digit year (1900..2028) & numeric anuita
    max_years, has_recent_year, anuita_czk = [], [], []
    for t in text_raw:
        years = [int(y) for y in re.findall(r"\b(19\d{2}|20[0-2]\d)\b", t) if 1900 <= int(y) <= 2028]
        if years:
            my = max(years)
            max_years.append(float(my))
            has_recent_year.append(1.0 if my >= 2020 else 0.0)
        else:
            max_years.append(np.nan)
            has_recent_year.append(0.0)
        anuita_czk.append(extract_anuita_czk(t))

    feats["text_max_year"] = max_years
    feats["text_has_recent_year"] = has_recent_year
    feats["text_anuita_czk"] = anuita_czk
    feats["text_anuita_log"] = np.log1p(feats["text_anuita_czk"])
    feats["text_anuita_per_m2"] = feats["text_anuita_czk"] / np.maximum(df["area"].astype(float).values, 1.0)
    return feats


class BaselineFeatureBuilder:
    """Clean, leak-free version of the colleague's tabular features."""

    def __init__(self, n_clusters: int = 10, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, train_df: pd.DataFrame, y_train: pd.Series) -> "BaselineFeatureBuilder":
        self.balcony_cap_ = float(train_df["balcony_area"].quantile(0.99))
        valid_floors = train_df["total_floors"] >= train_df["floor"]
        self.median_total_floors_ = float(train_df.loc[valid_floors, "total_floors"].median())
        self.poi_medians_ = {col: float(train_df[col].median()) for col in POI_NEAREST_COLS}

        ppm2 = y_train.values / train_df["area"].values
        top_idx = np.argsort(ppm2)[-max(1, int(len(train_df) * 0.1)) :]
        self.expensive_center_ = train_df.iloc[top_idx][["gps_lat", "gps_lon"]].mean().values

        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters, random_state=self.random_state, n_init=10
        ).fit(train_df[["gps_lat", "gps_lon"]])

        dummy_sample = pd.get_dummies(
            train_df[CAT_COLS], columns=CAT_COLS, drop_first=False, dtype=int
        )
        self.dummy_cols_ = list(dummy_sample.columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["gps_lat"] = df["gps_lat"].astype(float)
        out["gps_lon"] = df["gps_lon"].astype(float)
        out["area"] = df["area"].astype(float)
        out["area_log"] = np.log1p(out["area"])
        out["floor"] = df["floor"].astype(float)

        out["total_floors_missing"] = df["total_floors"].isna().astype(int)
        tf = df["total_floors"].copy()
        miss_tf = tf.isna()
        tf.loc[miss_tf] = np.maximum(self.median_total_floors_, df.loc[miss_tf, "floor"])
        out["total_floors"] = tf.astype(float)

        out["balcony_area_missing"] = df["balcony_area"].isna().astype(int)
        out["balcony_area"] = df["balcony_area"].clip(upper=self.balcony_cap_).fillna(0.0)
        out["cellar_area_missing"] = df["cellar_area"].isna().astype(int)
        out["cellar_area"] = df["cellar_area"].fillna(0.0)
        out["parking_missing"] = df["parking"].isna().astype(int)
        out["parking"] = df["parking"].fillna(0.0)

        out["elevator_missing"] = df["elevator"].isna().astype(int)
        out["elevator"] = df["elevator"].map({"Yes": 1.0, "No": 0.0}).fillna(0.0)

        for col in POI_NEAREST_COLS:
            out[f"{col}_missing"] = df[col].isna().astype(int)
            out[col] = df[col].fillna(self.poi_medians_[col])

        out["distance_expensive_center"] = (
            haversine_distances(
                np.radians(df[["gps_lat", "gps_lon"]]),
                np.radians([self.expensive_center_]),
            )[:, 0]
            * EARTH_RADIUS_KM
        )

        clusters = self.kmeans_.predict(df[["gps_lat", "gps_lon"]])
        for k in range(self.n_clusters):
            out[f"cluster_{k}"] = (clusters == k).astype(int)

        dummies = pd.get_dummies(df[CAT_COLS], columns=CAT_COLS, drop_first=False, dtype=int)
        dummies = dummies.reindex(columns=self.dummy_cols_, fill_value=0)
        out = pd.concat([out, dummies], axis=1)
        return out


class RichFeatureBuilderV2:
    """Comprehensive, fast, strictly leak-free feature builder (v2).

    Produces:
    - Numeric feature DataFrame (for GBDTs, Linear, MLP, ExtraTrees)
    - Categorical feature DataFrame (NATIVE_CAT_COLS as strings for CatBoost/LightGBM)
    """

    def __init__(self, random_state: int = 42, inner_folds: int = 5):
        self.random_state = random_state
        self.inner_folds = inner_folds

    def _compute_spatial_knn(
        self,
        ref_coords_rad: np.ndarray,
        ref_y: np.ndarray,
        query_coords_rad: np.ndarray,
        exclude_self: bool = False,
        ks: tuple[int, ...] = (3, 7, 15, 30, 60),
    ) -> dict[str, np.ndarray]:
        max_k = min(max(ks) + (1 if exclude_self else 0), len(ref_coords_rad))
        tree = BallTree(ref_coords_rad, metric="haversine")
        dists_rad, idxs = tree.query(query_coords_rad, k=max_k)
        dists_m = dists_rad * EARTH_RADIUS_KM * 1000.0

        if exclude_self:
            dists_m = dists_m[:, 1:]
            idxs = idxs[:, 1:]

        neigh_y = ref_y[idxs]
        res = {
            "nn1_dist_m": dists_m[:, 0],
            "nn1_dist_log": np.log1p(dists_m[:, 0]),
            "nn5_dist_m": dists_m[:, min(4, dists_m.shape[1] - 1)],
            "n_within_10m": (dists_m <= 10.0).sum(axis=1).astype(float),
            "n_within_100m": (dists_m <= 100.0).sum(axis=1).astype(float),
            "n_within_300m": (dists_m <= 300.0).sum(axis=1).astype(float),
            "n_within_1000m": (dists_m <= 1000.0).sum(axis=1).astype(float),
            "nn1_log_ppm2": neigh_y[:, 0],
        }

        # Same-building (<= 15m) average log_ppm2, smoothed toward k3 weighted mean
        same_bldg_mask = dists_m <= 15.0
        same_bldg_cnt = same_bldg_mask.sum(axis=1)
        w3 = 1.0 / (dists_m[:, :3] + 50.0)
        k3_wmean = (w3 * neigh_y[:, :3]).sum(axis=1) / w3.sum(axis=1)
        same_bldg_sum = (neigh_y * same_bldg_mask).sum(axis=1)
        res["same_bldg_log_ppm2"] = np.where(
            same_bldg_cnt > 0,
            (same_bldg_sum + 0.5 * k3_wmean) / (same_bldg_cnt + 0.5),
            k3_wmean,
        )

        for k in ks:
            k_eff = min(k, dists_m.shape[1])
            d_k = dists_m[:, :k_eff]
            y_k = neigh_y[:, :k_eff]
            w = 1.0 / (d_k + 50.0)
            res[f"knn_wmean_k{k}"] = (w * y_k).sum(axis=1) / w.sum(axis=1)
            if k in (7, 15):
                res[f"knn_med_k{k}"] = np.median(y_k, axis=1)
            if k == 15:
                res[f"knn_std_k{k}"] = np.std(y_k, axis=1)
        return res

    def _compute_group_spatial_knn(
        self,
        ref_df: pd.DataFrame,
        ref_y: np.ndarray,
        query_df: pd.DataFrame,
        group_col: str,
        exclude_self: bool,
        k: int = 10,
    ) -> np.ndarray:
        global_mean = float(np.mean(ref_y))
        out = np.full(len(query_df), global_mean, dtype=float)
        ref_vals = ref_df[group_col].values
        q_vals = query_df[group_col].values
        ref_coords = np.radians(ref_df[["gps_lat", "gps_lon"]].values)
        q_coords = np.radians(query_df[["gps_lat", "gps_lon"]].values)

        for g in np.unique(q_vals):
            r_mask = ref_vals == g
            q_mask = q_vals == g
            n_ref = int(r_mask.sum())
            if n_ref <= (1 if exclude_self else 0):
                continue
            k_eff = min(k + (1 if exclude_self else 0), n_ref)
            tree = BallTree(ref_coords[r_mask], metric="haversine")
            dists_rad, idxs = tree.query(q_coords[q_mask], k=k_eff)
            dists_m = dists_rad * EARTH_RADIUS_KM * 1000.0
            if exclude_self:
                dists_m = dists_m[:, 1:]
                idxs = idxs[:, 1:]
            y_sub = ref_y[r_mask][idxs]
            w = 1.0 / (dists_m + 50.0)
            out[q_mask] = (w * y_sub).sum(axis=1) / w.sum(axis=1)
        return out

    def _compute_text_knn(
        self,
        X_ref_tfidf,
        ref_y: np.ndarray,
        X_query_tfidf,
        exclude_self: bool = False,
    ) -> dict[str, np.ndarray]:
        k = 11 if exclude_self else 10
        nn = NearestNeighbors(n_neighbors=min(k, X_ref_tfidf.shape[0]), metric="cosine", algorithm="brute")
        nn.fit(X_ref_tfidf)
        dists, idxs = nn.kneighbors(X_query_tfidf)
        if exclude_self:
            dists = dists[:, 1:]
            idxs = idxs[:, 1:]
        sims = np.clip(1.0 - dists, 0.0, 1.0)
        y_n = ref_y[idxs]

        w3 = np.power(sims[:, :3], 2) + 1e-4
        w10 = np.power(sims[:, :10], 2) + 1e-4
        return {
            "text_nn1_sim": sims[:, 0],
            "text_nn1_log_ppm2": y_n[:, 0],
            "text_knn_wmean_k3": (w3 * y_n[:, :3]).sum(axis=1) / w3.sum(axis=1),
            "text_knn_wmean_k10": (w10 * y_n[:, :10]).sum(axis=1) / w10.sum(axis=1),
            "text_knn_med_k10": np.median(y_n[:, :10], axis=1),
        }

    def _build_base_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        out = pd.DataFrame(index=df.index)

        lat = df["gps_lat"].astype(float)
        lon = df["gps_lon"].astype(float)
        out["gps_lat"] = lat
        out["gps_lon"] = lon
        out["coord_sum"] = lat + lon
        out["coord_diff"] = lat - lon

        coords_rad = np.radians(df[["gps_lat", "gps_lon"]].values)
        for lm_name, (lm_lat, lm_lon) in LANDMARKS.items():
            out[f"dist_{lm_name}_km"] = (
                haversine_distances(coords_rad, np.radians([[lm_lat, lm_lon]]))[:, 0]
                * EARTH_RADIUS_KM
            )
        out["dist_expensive_center_km"] = (
            haversine_distances(coords_rad, np.radians([self.expensive_center_]))[:, 0]
            * EARTH_RADIUS_KM
        )
        # Empirically-parametrized distance decay from Old Town (29.7% binned span)
        d_ot = out["dist_old_town_km"]
        out["dist_old_town_inv"] = 1.0 / (d_ot + 1.0)
        out["dist_old_town_log"] = np.log1p(d_ot)
        out["dist_inner_hinge_5"] = np.maximum(0.0, 5.0 - d_ot)
        out["dist_outer_hinge_75"] = np.maximum(0.0, d_ot - 7.5)

        area = df["area"].astype(float)
        out["area"] = area
        out["area_log"] = np.log1p(area)
        out["area_sqrt"] = np.sqrt(area)
        out["area_inv"] = 1.0 / np.maximum(area, 1.0)
        # Empirically-parametrized area decay (37.8% binned span: fixed-cost hyperbola + hinges)
        out["area_inv_shifted"] = 1.0 / (area + 10.0)
        out["area_log_sq"] = (out["area_log"] - 4.1) ** 2
        out["area_hinge_55"] = np.maximum(0.0, area - 55.0)
        out["area_small_hinge_45"] = np.maximum(0.0, 45.0 - area)

        layout_df = parse_layout_features(df["layout"])
        out["n_rooms"] = layout_df["n_rooms"]
        out["is_kk"] = layout_df["is_kk"]
        out["is_atyp_or_large"] = layout_df["is_atyp_or_large"]
        out["area_per_room"] = area / np.maximum(out["n_rooms"], 1.0)

        floor = df["floor"].astype(float)
        out["floor"] = floor
        out["total_floors_missing"] = df["total_floors"].isna().astype(float)
        tf = df["total_floors"].copy()
        miss_tf = tf.isna()
        tf.loc[miss_tf] = np.maximum(self.median_total_floors_, floor.loc[miss_tf])
        tf = np.maximum(tf.astype(float), floor)
        out["total_floors"] = tf
        out["floor_ratio"] = floor / np.maximum(tf, 1.0)
        out["floors_from_top"] = tf - floor
        out["is_low_floor"] = (floor <= 2).astype(float)
        out["is_top_floor"] = (floor == tf).astype(float)
        out["is_high_rise"] = (tf >= 8).astype(float)
        out["high_floor_premium"] = np.maximum(0.0, floor - 6.0)
        out["tall_building_penalty"] = np.maximum(0.0, tf - 8.0)

        out["balcony_area_missing"] = df["balcony_area"].isna().astype(float)
        balc = df["balcony_area"].clip(upper=self.balcony_cap_).fillna(0.0)
        out["balcony_area"] = balc
        out["balcony_log"] = np.log1p(balc)
        out["balcony_ratio"] = balc / np.maximum(area, 1.0)
        out["balcony_excess_8"] = np.maximum(0.0, balc - 8.0)
        out["balcony_excess_8_log"] = np.log1p(out["balcony_excess_8"])
        out["has_large_terrace"] = (balc >= 10.0).astype(float)

        out["cellar_area_missing"] = df["cellar_area"].isna().astype(float)
        cell = df["cellar_area"].clip(upper=30.0).fillna(0.0)
        out["cellar_area"] = cell
        out["cellar_ratio"] = cell / np.maximum(area, 1.0)

        out["has_parking"] = df["parking"].notna().astype(float)
        out["elevator_missing"] = df["elevator"].isna().astype(float)
        out["elevator_yes"] = (df["elevator"] == "Yes").astype(float)
        out["elevator_no"] = (df["elevator"] == "No").astype(float)
        out["high_floor_no_elevator"] = ((floor >= 4) & (df["elevator"] == "No")).astype(float)

        out["effective_area"] = area + 0.5 * balc + 0.25 * cell
        out["effective_area_ratio"] = out["effective_area"] / np.maximum(area, 1.0)

        out["condition_ord"] = df["condition"].map(CONDITION_ORDER).fillna(3.0)
        out["is_druzstevni"] = (df["ownership"] == "Družstevní").astype(float)
        out["is_panel"] = (df["construction"] == "Panelová").astype(float)
        out["is_brick"] = (df["construction"] == "Cihlová").astype(float)
        out["druzstevni_x_novy"] = (
            (df["ownership"] == "Družstevní") & (df["condition"] == "Nový")
        ).astype(float)

        poi_vals = []
        poi_miss_cnt = np.zeros(len(df), dtype=float)
        for col in POI_NEAREST_COLS:
            m = df[col].isna().astype(float)
            poi_miss_cnt += m.values
            v = df[col].fillna(self.poi_medians_[col]).astype(float)
            out[f"{col}_log"] = np.log1p(v)
            poi_vals.append(v.values)
        poi_mat = np.vstack(poi_vals)
        out["poi_missing_count"] = poi_miss_cnt
        out["poi_mean_dist_log"] = np.log1p(np.mean(poi_mat, axis=0))
        out["poi_min_dist_log"] = np.log1p(np.min(poi_mat, axis=0))

        fs = pd.to_datetime(df["first_seen"])
        ls = pd.to_datetime(df["last_seen"])
        ref_date = pd.Timestamp("2025-06-27")
        out["first_seen_day"] = (fs - ref_date).dt.days.astype(float)
        out["first_seen_late_hinge"] = np.maximum(0.0, out["first_seen_day"] - 60.0)
        out["last_seen_day"] = (ls - ref_date).dt.days.astype(float)
        dom = np.maximum((ls - fs).dt.days.astype(float), 0.0)
        out["days_on_market"] = dom
        out["days_on_market_log"] = np.log1p(dom)
        out["dom_is_zero"] = (dom == 0.0).astype(float)
        out["dom_sqrt"] = np.sqrt(dom)
        out["dom_sat_30"] = dom / (dom + 30.0)
        out["still_listed_end"] = (ls >= pd.Timestamp("2025-11-13")).astype(float)

        out["kmeans_15"] = self.kmeans15_.predict(df[["gps_lat", "gps_lon"]]).astype(float)

        txt_feats = extract_text_regex_features(df)
        txt_feats["text_max_year"] = txt_feats["text_max_year"].fillna(self.median_text_year_)
        out = pd.concat([out, txt_feats], axis=1)

        out["druzstevni_x_anuita"] = out["is_druzstevni"] * out["kw_anuita"]
        out["druzstevni_x_nesplacena"] = out["is_druzstevni"] * out["kw_nesplacena_anuita"]
        out["terasa_x_balcony"] = out["kw_terasa"] * out["balcony_area"]

        dummies = pd.get_dummies(df[CAT_COLS], columns=CAT_COLS, drop_first=False, dtype=float)
        dummies = dummies.reindex(columns=self.dummy_cols_, fill_value=0.0)
        out = pd.concat([out, dummies], axis=1)

        # Native categorical DataFrame (for CatBoost / TabICLv2)
        streets, districts, neighborhoods = parse_address_series(df["address"])
        cats = pd.DataFrame(
            {
                "cat_street": streets.astype(str),
                "cat_district": districts.astype(str),
                "cat_neighborhood": neighborhoods.astype(str),
                "cat_layout": df["layout"].fillna("NA").astype(str),
                "cat_construction": df["construction"].fillna("NA").astype(str),
                "cat_condition": df["condition"].fillna("NA").astype(str),
                "cat_ownership": df["ownership"].fillna("NA").astype(str),
                "cat_elevator": df["elevator"].fillna("NA").astype(str),
            },
            index=df.index,
        )
        return out, cats

    def _smooth_te_fit(self, series: pd.Series, y: np.ndarray, m: float = 10.0) -> tuple[dict, float]:
        global_mean = float(np.mean(y))
        df_tmp = pd.DataFrame({"k": series.values, "y": y})
        stats = df_tmp.groupby("k")["y"].agg(["count", "mean"])
        smooth = (stats["count"] * stats["mean"] + m * global_mean) / (stats["count"] + m)
        return smooth.to_dict(), global_mean

    def fit_transform_train(
        self, train_df: pd.DataFrame, y_train: pd.Series
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fit on train_df and return (X_num_train, X_cat_train) strictly leak-free."""
        y_log_ppm2 = np.log(y_train.values / train_df["area"].values)
        self.global_mean_ = float(np.mean(y_log_ppm2))

        self.balcony_cap_ = float(train_df["balcony_area"].quantile(0.99))
        valid_floors = train_df["total_floors"] >= train_df["floor"]
        self.median_total_floors_ = float(train_df.loc[valid_floors, "total_floors"].median())
        self.poi_medians_ = {col: float(train_df[col].median()) for col in POI_NEAREST_COLS}

        ppm2 = y_train.values / train_df["area"].values
        top_idx = np.argsort(ppm2)[-max(1, int(len(train_df) * 0.1)) :]
        self.expensive_center_ = train_df.iloc[top_idx][["gps_lat", "gps_lon"]].mean().values

        self.kmeans15_ = KMeans(n_clusters=15, random_state=self.random_state, n_init=10).fit(
            train_df[["gps_lat", "gps_lon"]]
        )
        dummy_sample = pd.get_dummies(
            train_df[CAT_COLS], columns=CAT_COLS, drop_first=False, dtype=float
        )
        self.dummy_cols_ = list(dummy_sample.columns)
        self.median_text_year_ = float(extract_text_regex_features(train_df)["text_max_year"].median())

        base, cats = self._build_base_features(train_df)

        # Spatial kNN (strictly exclude self)
        self.ref_df_ = train_df[["gps_lat", "gps_lon", "ownership", "construction", "condition"]].reset_index(drop=True)
        self.ref_df_["own_cond"] = self.ref_df_["ownership"].astype(str) + "_" + self.ref_df_["condition"].astype(str)
        self.ref_coords_rad_ = np.radians(train_df[["gps_lat", "gps_lon"]].values)
        self.ref_y_ = y_log_ppm2.copy()

        for k, v in self._compute_spatial_knn(
            self.ref_coords_rad_, self.ref_y_, self.ref_coords_rad_, exclude_self=True
        ).items():
            base[k] = v

        base["knn_same_ownership"] = self._compute_group_spatial_knn(
            self.ref_df_, self.ref_y_, self.ref_df_, "ownership", exclude_self=True, k=10
        )
        base["knn_same_construction"] = self._compute_group_spatial_knn(
            self.ref_df_, self.ref_y_, self.ref_df_, "construction", exclude_self=True, k=10
        )
        base["knn_same_own_cond"] = self._compute_group_spatial_knn(
            self.ref_df_, self.ref_y_, self.ref_df_, "own_cond", exclude_self=True, k=8
        )

        # Target encodings + inner-CV OOF
        streets = cats["cat_street"]
        districts = cats["cat_district"]
        neighborhoods = cats["cat_neighborhood"]
        neigh_const = neighborhoods + "_" + train_df["construction"].astype(str)
        neigh_own = neighborhoods + "_" + train_df["ownership"].astype(str)
        neigh_cond = neighborhoods + "_" + train_df["condition"].astype(str)

        te_defs = [
            ("te_neighborhood", neighborhoods, 10.0),
            ("te_district", districts, 15.0),
            ("te_street", streets, 5.0),
            ("te_neigh_const", neigh_const, 10.0),
            ("te_neigh_own", neigh_own, 10.0),
            ("te_neigh_cond", neigh_cond, 10.0),
        ]
        self.te_maps_ = {name: self._smooth_te_fit(ser, y_log_ppm2, m=m) for name, ser, m in te_defs}

        # Vectorize word & char TF-IDF on train_df
        corpus = (train_df["address"].fillna("") + " " + train_df["text"].fillna("")).values
        self.word_vec_ = TfidfVectorizer(
            max_features=18000, ngram_range=(1, 2), min_df=3, sublinear_tf=True
        )
        X_w_all = self.word_vec_.fit_transform(corpus)

        self.char_vec_ = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 4), max_features=18000, min_df=5, sublinear_tf=True
        )
        X_c_all = self.char_vec_.fit_transform(corpus)
        self.ref_tfidf_word_ = X_w_all

        # Text cosine-similarity kNN (strictly exclude self!)
        for k, v in self._compute_text_knn(X_w_all, y_log_ppm2, X_w_all, exclude_self=True).items():
            base[k] = v

        # Inner K-fold OOF for target encodings + Ridge + Huber text models
        kf = KFold(n_splits=self.inner_folds, shuffle=True, random_state=self.random_state)
        oof_te = {name: np.zeros(len(train_df)) for name, _, _ in te_defs}
        oof_word_a1 = np.zeros(len(train_df))
        oof_word_a8 = np.zeros(len(train_df))
        oof_word_resid = np.zeros(len(train_df))
        oof_word_huber = np.zeros(len(train_df))
        oof_char_a5 = np.zeros(len(train_df))

        knn_ref = base["knn_wmean_k15"].values
        resid_target = y_log_ppm2 - knn_ref

        for itr, iva in kf.split(train_df):
            for name, ser, m in te_defs:
                mp, gm = self._smooth_te_fit(ser.iloc[itr], y_log_ppm2[itr], m=m)
                oof_te[name][iva] = ser.iloc[iva].map(mp).fillna(gm).values

            oof_word_a1[iva] = Ridge(alpha=1.5).fit(X_w_all[itr], y_log_ppm2[itr]).predict(X_w_all[iva])
            oof_word_a8[iva] = Ridge(alpha=8.0).fit(X_w_all[itr], y_log_ppm2[itr]).predict(X_w_all[iva])
            oof_word_resid[iva] = Ridge(alpha=3.0).fit(X_w_all[itr], resid_target[itr]).predict(X_w_all[iva])
            oof_word_huber[iva] = SGDRegressor(
                loss="huber", epsilon=0.1, alpha=1e-4, max_iter=1000, random_state=self.random_state
            ).fit(X_w_all[itr], y_log_ppm2[itr]).predict(X_w_all[iva])
            oof_char_a5[iva] = Ridge(alpha=5.0).fit(X_c_all[itr], y_log_ppm2[itr]).predict(X_c_all[iva])

        for name, vals in oof_te.items():
            base[name] = vals

        base["oof_tfidf_word_a1"] = oof_word_a1
        base["oof_tfidf_word_a8"] = oof_word_a8
        base["oof_tfidf_word_resid"] = oof_word_resid
        base["oof_tfidf_word_huber"] = oof_word_huber
        base["oof_tfidf_char_a5"] = oof_char_a5
        base["oof_spatial_plus_text_resid"] = knn_ref + oof_word_resid
        base["oof_text_minus_spatial"] = oof_word_a1 - knn_ref

        # Fit full text models for transform()
        self.ridge_word_a1_ = Ridge(alpha=1.5).fit(X_w_all, y_log_ppm2)
        self.ridge_word_a8_ = Ridge(alpha=8.0).fit(X_w_all, y_log_ppm2)
        self.ridge_word_resid_ = Ridge(alpha=3.0).fit(X_w_all, resid_target)
        self.huber_word_ = SGDRegressor(
            loss="huber", epsilon=0.1, alpha=1e-4, max_iter=1000, random_state=self.random_state
        ).fit(X_w_all, y_log_ppm2)
        self.ridge_char_a5_ = Ridge(alpha=5.0).fit(X_c_all, y_log_ppm2)

        self.svd_ = TruncatedSVD(n_components=12, random_state=self.random_state)
        svd_tr = self.svd_.fit_transform(X_w_all)
        for i in range(svd_tr.shape[1]):
            base[f"text_svd_{i}"] = svd_tr[:, i]

        self.street_counts_ = streets.value_counts().to_dict()
        self.neigh_counts_ = neighborhoods.value_counts().to_dict()
        base["street_freq"] = streets.map(self.street_counts_).fillna(0).astype(float)
        base["neigh_freq"] = neighborhoods.map(self.neigh_counts_).fillna(0).astype(float)

        self.feature_cols_ = list(base.columns)
        return base, cats

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Transform validation / holdout / submission DataFrame using fitted stats."""
        base, cats = self._build_base_features(df)

        q_coords_rad = np.radians(df[["gps_lat", "gps_lon"]].values)
        for k, v in self._compute_spatial_knn(
            self.ref_coords_rad_, self.ref_y_, q_coords_rad, exclude_self=False
        ).items():
            base[k] = v

        q_sub = df[["gps_lat", "gps_lon", "ownership", "construction", "condition"]].reset_index(drop=True)
        q_sub["own_cond"] = q_sub["ownership"].astype(str) + "_" + q_sub["condition"].astype(str)
        base["knn_same_ownership"] = self._compute_group_spatial_knn(
            self.ref_df_, self.ref_y_, q_sub, "ownership", exclude_self=False, k=10
        )
        base["knn_same_construction"] = self._compute_group_spatial_knn(
            self.ref_df_, self.ref_y_, q_sub, "construction", exclude_self=False, k=10
        )
        base["knn_same_own_cond"] = self._compute_group_spatial_knn(
            self.ref_df_, self.ref_y_, q_sub, "own_cond", exclude_self=False, k=8
        )

        streets = cats["cat_street"]
        districts = cats["cat_district"]
        neighborhoods = cats["cat_neighborhood"]
        neigh_const = neighborhoods + "_" + df["construction"].astype(str)
        neigh_own = neighborhoods + "_" + df["ownership"].astype(str)
        neigh_cond = neighborhoods + "_" + df["condition"].astype(str)

        for name, ser in [
            ("te_neighborhood", neighborhoods),
            ("te_district", districts),
            ("te_street", streets),
            ("te_neigh_const", neigh_const),
            ("te_neigh_own", neigh_own),
            ("te_neigh_cond", neigh_cond),
        ]:
            mp, gm = self.te_maps_[name]
            base[name] = ser.map(mp).fillna(gm).values

        corpus = (df["address"].fillna("") + " " + df["text"].fillna("")).values
        X_w = self.word_vec_.transform(corpus)
        X_c = self.char_vec_.transform(corpus)

        for k, v in self._compute_text_knn(self.ref_tfidf_word_, self.ref_y_, X_w, exclude_self=False).items():
            base[k] = v

        base["oof_tfidf_word_a1"] = self.ridge_word_a1_.predict(X_w)
        base["oof_tfidf_word_a8"] = self.ridge_word_a8_.predict(X_w)
        resid_pred = self.ridge_word_resid_.predict(X_w)
        base["oof_tfidf_word_resid"] = resid_pred
        base["oof_tfidf_word_huber"] = self.huber_word_.predict(X_w)
        base["oof_tfidf_char_a5"] = self.ridge_char_a5_.predict(X_c)
        base["oof_spatial_plus_text_resid"] = base["knn_wmean_k15"].values + resid_pred
        base["oof_text_minus_spatial"] = base["oof_tfidf_word_a1"].values - base["knn_wmean_k15"].values

        svd_va = self.svd_.transform(X_w)
        for i in range(svd_va.shape[1]):
            base[f"text_svd_{i}"] = svd_va[:, i]

        base["street_freq"] = streets.map(self.street_counts_).fillna(0).astype(float)
        base["neigh_freq"] = neighborhoods.map(self.neigh_counts_).fillna(0).astype(float)

        return base[self.feature_cols_], cats
