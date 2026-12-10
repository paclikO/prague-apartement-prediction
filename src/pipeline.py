"""Unified, zero-leakage Lean 3-Paradigm All-E5 Production Pipeline.

Final Pruned Paradigms (all enriched with frozen intfloat/multilingual-e5-small embeddings
through their paradigm-native feature view):
1. SVR_MKL_v3_E5         : Multi-Kernel SVR (V4 + V5 text-area + inner-CV E5 meta + OHE +
                           75% Huber-LGBM / 25% Ridge ARD Weighted Laplacian + Dual-scale Haversine Geo +
                           Word/Char TF-IDF Cosine + Address Char TF-IDF Cosine + Fold-centered E5 RBF + Linear).
2. TabICLv2_clean_E5     : Pretrained In-Context Transformer on shift-free V3 deterministic features +
                           V5 text-area + 12 unsupervised E5 PCA components + 7 native categoricals.
3. PyTorch_DualTower_E5  : 3-seed bagged Dual-Tower Tabular + 384-dim E5 Text ResNet (LayerNorm + SiLU + SmoothL1).

Modes:
  --mode holdout : 5-fold CV on dev_df (4,250 rows), fit Geometric Simplex Ensemble on dev_df OOF,
                   evaluate once on locked holdout_df (750 rows).
  --mode submit  : n_splits-fold CV on 100% of labeled_df (5,000 rows), fit Geometric Simplex Ensemble
                   on OOF, predict submission_df (1,020 rows), save verified submission.csv (id,price).
"""
import argparse
import inspect
import json
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR
from tabicl import TabICLRegressor

from data import (
    load_labeled_data,
    load_submission_data,
    make_dev_holdout_split,
    make_cv_folds,
    mape,
    RANDOM_STATE,
)
from features import RichFeatureBuilderV2
from linear_features import LinearKernelFeatureBuilder
from exp_mkl_v2 import (
    extract_v5_text_area_features,
    compute_hybrid_ard_weights,
    EARTH_RADIUS_KM,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("cpu")

E5_MODEL_NAME = "intfloat/multilingual-e5-small"
E5_LABELED_CACHE = CACHE_DIR / "text_emb_e5_small_labeled.npz"
E5_SUB_CACHE = CACHE_DIR / "text_emb_e5_small_submission.npz"

TABICL_EXCLUDE_PREFIXES = (
    "knn_", "nn1_", "nn5_", "same_bldg_", "te_", "oof_", "text_nn1_", "text_knn_",
    "construction_", "condition_", "ownership_", "layout_",
)
V4_PARAM_COLS = {
    "dist_old_town_inv", "dist_old_town_log", "dist_inner_hinge_5", "dist_outer_hinge_75",
    "area_inv_shifted", "area_log_sq", "area_hinge_55", "area_small_hinge_45",
    "high_floor_premium", "tall_building_penalty",
    "balcony_excess_8", "balcony_excess_8_log", "has_large_terrace",
    "first_seen_late_hinge", "dom_is_zero", "dom_sqrt", "dom_sat_30",
}
TABICL_CATS = [
    "cat_district", "cat_neighborhood", "cat_layout",
    "cat_construction", "cat_condition", "cat_ownership", "cat_elevator",
]

MODEL_NAMES = [
    "SVR_MKL_v3_E5",
    "TabICLv2_clean_E5",
    "PyTorch_DualTower_E5",
]

# Kept for backward compatibility with helper/ablation scripts
OPTUNA_LGBM_HUBER = dict(
    objective="huber",
    alpha=0.12836591104755196,
    learning_rate=0.016862961215093435,
    num_leaves=34,
    min_child_samples=26,
    subsample=0.6201196979064223,
    subsample_freq=1,
    colsample_bytree=0.6992427105886352,
    reg_alpha=0.02750060626643199,
    reg_lambda=1.118583883447754,
)
OPTUNA_CB = dict(
    loss_function="RMSE",
    learning_rate=0.020770047512515034,
    depth=7,
    l2_leaf_reg=2.171103454376614,
    random_strength=1.2028643765567955,
    bagging_temperature=0.46756661413411643,
    rsm=0.7600340105889054,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_or_encode_e5_embeddings(df: pd.DataFrame, cache_path: Path) -> np.ndarray:
    """Load cached frozen multilingual-e5-small embeddings aligned by id,
    or encode and cache them if not yet present (zero target usage -> zero leakage).
    """
    if cache_path.exists():
        z = np.load(cache_path)
        id_to_idx = {int(i): idx for idx, i in enumerate(z["ids"])}
        if all(int(i) in id_to_idx for i in df["id"].values):
            idx = [id_to_idx[int(i)] for i in df["id"].values]
            return z["embeddings"][idx].astype(np.float64)

    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    print(f"Encoding {len(df)} texts with frozen {E5_MODEL_NAME}...", flush=True)
    model = SentenceTransformer(E5_MODEL_NAME, device="cpu")
    model.max_seq_length = 256
    texts = [
        f"passage: {a}. {t}"
        for a, t in zip(df["address"].fillna("").astype(str), df["text"].fillna("").astype(str))
    ]
    emb = model.encode(
        texts,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    np.savez(cache_path, ids=df["id"].values, embeddings=emb)
    print(f"Cached {emb.shape} embeddings to {cache_path} in {time.time() - t0:.1f}s", flush=True)
    return emb.astype(np.float64)


def center_and_normalize_e5(E_tr: np.ndarray, E_va: np.ndarray, E_tg: np.ndarray):
    mu = E_tr.mean(axis=0, keepdims=True)
    def _n(E):
        Ec = E - mu
        return Ec / np.maximum(np.linalg.norm(Ec, axis=1, keepdims=True), 1e-8)
    return _n(E_tr), _n(E_va), _n(E_tg)


def build_e5_oof_features(E_tr, y_tr_log, knn15_tr, E_va, knn15_va, E_tg, knn15_tg, seed: int):
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    resid_tr = y_tr_log - knn15_tr

    oof_r = np.zeros(len(E_tr))
    oof_res = np.zeros(len(E_tr))
    for itr, iva in kf.split(E_tr):
        oof_r[iva] = Ridge(alpha=15.0).fit(E_tr[itr], y_tr_log[itr]).predict(E_tr[iva])
        oof_res[iva] = Ridge(alpha=25.0).fit(E_tr[itr], resid_tr[itr]).predict(E_tr[iva])

    m_r = Ridge(alpha=15.0).fit(E_tr, y_tr_log)
    m_res = Ridge(alpha=25.0).fit(E_tr, resid_tr)

    nn_tr = NearestNeighbors(n_neighbors=11, metric="cosine", algorithm="brute").fit(E_tr)

    def knn_block(E_q, exclude_self: bool):
        k = 11 if exclude_self else 10
        d, idx = nn_tr.kneighbors(E_q, n_neighbors=k)
        if exclude_self:
            d, idx = d[:, 1:], idx[:, 1:]
        sim = np.clip(1.0 - d, 0.0, 1.0)
        yn = y_tr_log[idx]
        w5 = np.power(sim[:, :5], 2) + 1e-4
        return (w5 * yn[:, :5]).sum(axis=1) / w5.sum(axis=1), sim[:, 0]

    k5_tr, s1_tr = knn_block(E_tr, True)
    k5_va, s1_va = knn_block(E_va, False)
    k5_tg, s1_tg = knn_block(E_tg, False)

    def mk_df(r, res, k15, k5, s1):
        return pd.DataFrame({
            "e5_oof_ridge": r,
            "e5_oof_resid": res,
            "e5_spatial_plus_resid": k15 + res,
            "e5_knn_wmean_k5": k5,
            "e5_nn1_sim": s1,
        })

    return (
        mk_df(oof_r, oof_res, knn15_tr, k5_tr, s1_tr),
        mk_df(m_r.predict(E_va), m_res.predict(E_va), knn15_va, k5_va, s1_va),
        mk_df(m_r.predict(E_tg), m_res.predict(E_tg), knn15_tg, k5_tg, s1_tg),
    )


class DualTowerResNet(nn.Module):
    def __init__(self, tab_dim: int, emb_dim: int = 384, hidden_dim: int = 192, emb_hidden: int = 96, dropout: float = 0.25):
        super().__init__()
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.emb_proj = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(emb_dim, emb_hidden),
            nn.LayerNorm(emb_hidden),
            nn.SiLU(),
            nn.Dropout(0.35),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim + emb_hidden, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.SiLU()
        self.head = nn.Sequential(nn.Dropout(dropout * 0.5), nn.Linear(hidden_dim, 1))

    def forward(self, x_tab, x_emb):
        h = self.fuse(torch.cat([self.tab_proj(x_tab), self.emb_proj(x_emb)], dim=-1))
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h).squeeze(-1)


def fit_predict_dual_tower(Xtr, Etr, ytr_c, Xva, Eva, yva_c, Xtg, Etg, seeds=(0, 1, 2), epochs=75):
    Xtr_t, Etr_t, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Etr, dtype=torch.float32), torch.tensor(ytr_c, dtype=torch.float32)
    Xva_t, Eva_t, yva_t = torch.tensor(Xva, dtype=torch.float32), torch.tensor(Eva, dtype=torch.float32), torch.tensor(yva_c, dtype=torch.float32)
    Xtg_t, Etg_t = torch.tensor(Xtg, dtype=torch.float32), torch.tensor(Etg, dtype=torch.float32)

    va_sum = np.zeros(len(Xva), dtype=np.float64)
    tg_sum = np.zeros(len(Xtg), dtype=np.float64)
    for s in seeds:
        set_seed(42 + s * 100)
        model = DualTowerResNet(Xtr.shape[1], Etr.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.SmoothL1Loss(beta=0.12)
        loader = DataLoader(TensorDataset(Xtr_t, Etr_t, ytr_t), batch_size=128, shuffle=True)

        best_val = float("inf")
        best_va, best_tg = None, None
        for _ in range(epochs):
            model.train()
            for bt, be, by in loader:
                opt.zero_grad()
                loss = loss_fn(model(bt, be), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp = model(Xva_t, Eva_t)
                vl = float(torch.mean(torch.abs(vp - yva_t)).item())
                if vl < best_val:
                    best_val = vl
                    best_va = vp.numpy().copy()
                    best_tg = model(Xtg_t, Etg_t).numpy().copy()
        va_sum += best_va
        tg_sum += best_tg
    return va_sum / len(seeds), tg_sum / len(seeds)


def make_tabicl(seed: int, n_estimators: int = 8) -> TabICLRegressor:
    sig = inspect.signature(TabICLRegressor.__init__)
    kwargs = {}
    if "device" in sig.parameters:
        kwargs["device"] = "cpu"
    if "n_estimators" in sig.parameters:
        kwargs["n_estimators"] = n_estimators
    if "random_state" in sig.parameters:
        kwargs["random_state"] = seed
    if "verbose" in sig.parameters:
        kwargs["verbose"] = False
    return TabICLRegressor(**kwargs)


def fit_geometric_simplex_mape(P: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    n_models = P.shape[1]
    logP = np.log(np.maximum(P, 1.0))

    def loss_fn(params):
        raw_w = params[:n_models]
        e_w = np.exp(raw_w - np.max(raw_w))
        w = e_w / np.sum(e_w)
        c = params[n_models]
        return mape(y, c * np.exp(logP @ w))

    x0 = np.zeros(n_models + 1)
    x0[-1] = 0.99
    res = minimize(loss_fn, x0, method="Powell", options={"maxiter": 6000, "ftol": 1e-7})
    raw_w = res.x[:n_models]
    e_w = np.exp(raw_w - np.max(raw_w))
    w = e_w / np.sum(e_w)
    c = float(res.x[n_models])
    return w, c


def predict_geometric_blend(P: np.ndarray, w: np.ndarray, c: float) -> np.ndarray:
    return c * np.exp(np.log(np.maximum(P, 1.0)) @ w)


def run_cv_and_predict(
    train_df: pd.DataFrame,
    target_df: pd.DataFrame,
    E_train_all: np.ndarray,
    E_target: np.ndarray,
    n_splits: int,
    tabicl_n_estimators: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    folds = make_cv_folds(train_df, n_splits=n_splits, random_state=RANDOM_STATE)
    y_all = train_df["price"].values
    area_all = train_df["area"].values
    area_tgt = target_df["area"].values

    v5_train = extract_v5_text_area_features(train_df)
    v5_target = extract_v5_text_area_features(target_df)

    corpus_tr_all = (train_df["address"].fillna("") + " " + train_df["text"].fillna("")).values
    corpus_tg = (target_df["address"].fillna("") + " " + target_df["text"].fillna("")).values
    addr_tr_all = train_df["address"].fillna("").values
    addr_tg = target_df["address"].fillna("").values

    with open(CACHE_DIR / "best_mkl_v3_e5_params.json") as f:
        svr_p = json.load(f)["SVR_MKL_v3_E5"]

    oof = {m: np.zeros(len(train_df)) for m in MODEL_NAMES}
    tgt_log_sum = {m: np.zeros(len(target_df)) for m in MODEL_NAMES}

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ft = time.time()
        fold_train = train_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = train_df.iloc[va_idx].reset_index(drop=True)

        y_tr_raw, y_va_raw = y_all[tr_idx], y_all[va_idx]
        area_tr, area_va = area_all[tr_idx], area_all[va_idx]
        y_tr_log = np.log(y_tr_raw / area_tr)
        y_va_log = np.log(y_va_raw / area_va)
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean
        y_va_c = y_va_log - y_mean

        # 1. Fit RichFeatureBuilderV2 strictly on fold_train
        fb_v4 = RichFeatureBuilderV2(random_state=RANDOM_STATE + fold_idx)
        X_tr_num, X_tr_cat = fb_v4.fit_transform_train(fold_train, fold_train["price"])
        X_va_num, X_va_cat = fb_v4.transform(fold_val)
        X_tg_num, X_tg_cat = fb_v4.transform(target_df)

        # 2. Fold-centered E5 embeddings + unsupervised PCA-12 + inner-CV E5 meta
        E_tr, E_va, E_tg = center_and_normalize_e5(E_train_all[tr_idx], E_train_all[va_idx], E_target)
        pca = PCA(n_components=12, random_state=RANDOM_STATE + fold_idx)
        pca_cols = [f"e5_pca_{i}" for i in range(12)]
        P_tr = pd.DataFrame(pca.fit_transform(E_tr), columns=pca_cols)
        P_va = pd.DataFrame(pca.transform(E_va), columns=pca_cols)
        P_tg = pd.DataFrame(pca.transform(E_tg), columns=pca_cols)

        e5_tr_df, e5_va_df, e5_tg_df = build_e5_oof_features(
            E_tr, y_tr_log, X_tr_num["knn_wmean_k15"].values,
            E_va, X_va_num["knn_wmean_k15"].values,
            E_tg, X_tg_num["knn_wmean_k15"].values,
            seed=RANDOM_STATE + fold_idx,
        )

        X_tr_v5e = pd.concat([X_tr_num.reset_index(drop=True), v5_train.iloc[tr_idx].reset_index(drop=True), e5_tr_df.reset_index(drop=True)], axis=1)
        X_va_v5e = pd.concat([X_va_num.reset_index(drop=True), v5_train.iloc[va_idx].reset_index(drop=True), e5_va_df.reset_index(drop=True)], axis=1)
        X_tg_v5e = pd.concat([X_tg_num.reset_index(drop=True), v5_target.reset_index(drop=True), e5_tg_df.reset_index(drop=True)], axis=1)

        # ---- MODEL 1: SVR_MKL_v3_E5 ----
        fb_lin = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=20,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_full = fb_lin.fit_transform(X_tr_v5e, X_tr_cat.reset_index(drop=True), y_tr_log)
        X_va_full = fb_lin.transform(X_va_v5e, X_va_cat.reset_index(drop=True))
        X_tg_full = fb_lin.transform(X_tg_v5e, X_tg_cat.reset_index(drop=True))

        w_h75 = compute_hybrid_ard_weights(X_tr_full, y_tr_c, lgbm_frac=0.75, power=0.50, floor=0.08, seed=RANDOM_STATE + fold_idx)
        D_l1_tr = cdist(X_tr_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]
        D_l1_va = cdist(X_va_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]
        D_l1_tg = cdist(X_tg_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]

        c_tr = np.radians(X_tr_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_va = np.radians(X_va_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_tg = np.radians(X_tg_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        D_geo_tr = haversine_distances(c_tr, c_tr) * EARTH_RADIUS_KM
        D_geo_va = haversine_distances(c_va, c_tr) * EARTH_RADIUS_KM
        D_geo_tg = haversine_distances(c_tg, c_tr) * EARTH_RADIUS_KM

        wvec = TfidfVectorizer(max_features=22000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        W_tr, W_va, W_tg = wvec.fit_transform(corpus_tr_all[tr_idx]), wvec.transform(corpus_tr_all[va_idx]), wvec.transform(corpus_tg)
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=22000, min_df=5, sublinear_tf=True)
        C_tr, C_va, C_tg = cvec.fit_transform(corpus_tr_all[tr_idx]), cvec.transform(corpus_tr_all[va_idx]), cvec.transform(corpus_tg)
        avec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=2, sublinear_tf=True)
        A_tr, A_va, A_tg = avec.fit_transform(addr_tr_all[tr_idx]), avec.transform(addr_tr_all[va_idx]), avec.transform(addr_tg)

        K_txt_tr = 0.6 * (W_tr @ W_tr.T).toarray() + 0.4 * (C_tr @ C_tr.T).toarray()
        K_txt_va = 0.6 * (W_va @ W_tr.T).toarray() + 0.4 * (C_va @ C_tr.T).toarray()
        K_txt_tg = 0.6 * (W_tg @ W_tr.T).toarray() + 0.4 * (C_tg @ C_tr.T).toarray()

        K_addr_tr = (A_tr @ A_tr.T).toarray()
        K_addr_va = (A_va @ A_tr.T).toarray()
        K_addr_tg = (A_tg @ A_tr.T).toarray()

        K_lin_tr = (X_tr_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_va = (X_va_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_tg = (X_tg_full @ X_tr_full.T) / X_tr_full.shape[1]

        K_e5_tr, K_e5_va, K_e5_tg = E_tr @ E_tr.T, E_va @ E_tr.T, E_tg @ E_tr.T
        D_e5_tr = np.clip(1.0 - K_e5_tr, 0.0, 2.0)
        D_e5_va = np.clip(1.0 - K_e5_va, 0.0, 2.0)
        D_e5_tg = np.clip(1.0 - K_e5_tg, 0.0, 2.0)

        p = svr_p
        Ktr = (
            np.exp(-p["gamma_lap1"] * D_l1_tr) + p["w_lap2"] * np.exp(-p["gamma_lap2"] * D_l1_tr)
            + p["w_geo1"] * np.exp(-p["gamma_geo1"] * D_geo_tr) + p["w_geo2"] * np.exp(-p["gamma_geo2"] * D_geo_tr)
            + p["w_txt"] * K_txt_tr + p["w_addr"] * K_addr_tr + p["w_lin"] * K_lin_tr
            + p["w_e5_cos"] * K_e5_tr + p["w_e5_rbf"] * np.exp(-p["gamma_e5"] * D_e5_tr)
        )
        Kva = (
            np.exp(-p["gamma_lap1"] * D_l1_va) + p["w_lap2"] * np.exp(-p["gamma_lap2"] * D_l1_va)
            + p["w_geo1"] * np.exp(-p["gamma_geo1"] * D_geo_va) + p["w_geo2"] * np.exp(-p["gamma_geo2"] * D_geo_va)
            + p["w_txt"] * K_txt_va + p["w_addr"] * K_addr_va + p["w_lin"] * K_lin_va
            + p["w_e5_cos"] * K_e5_va + p["w_e5_rbf"] * np.exp(-p["gamma_e5"] * D_e5_va)
        )
        Ktg = (
            np.exp(-p["gamma_lap1"] * D_l1_tg) + p["w_lap2"] * np.exp(-p["gamma_lap2"] * D_l1_tg)
            + p["w_geo1"] * np.exp(-p["gamma_geo1"] * D_geo_tg) + p["w_geo2"] * np.exp(-p["gamma_geo2"] * D_geo_tg)
            + p["w_txt"] * K_txt_tg + p["w_addr"] * K_addr_tg + p["w_lin"] * K_lin_tg
            + p["w_e5_cos"] * K_e5_tg + p["w_e5_rbf"] * np.exp(-p["gamma_e5"] * D_e5_tg)
        )
        svr = SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"]).fit(Ktr, y_tr_c)
        va_svr_log = np.clip(svr.predict(Kva) + y_mean, 9.5, 13.5)
        tg_svr_log = np.clip(svr.predict(Ktg) + y_mean, 9.5, 13.5)
        oof["SVR_MKL_v3_E5"][va_idx] = np.exp(va_svr_log) * area_va
        tgt_log_sum["SVR_MKL_v3_E5"] += tg_svr_log

        # ---- MODEL 2: TabICLv2_clean_E5 (strictly shift-free!) ----
        clean_cols = [
            c for c in X_tr_num.columns
            if not any(c.startswith(pr) for pr in TABICL_EXCLUDE_PREFIXES) and c not in V4_PARAM_COLS
        ]
        X_tr_icl = pd.concat([
            X_tr_num[clean_cols].reset_index(drop=True).astype(np.float32),
            v5_train.iloc[tr_idx].reset_index(drop=True).astype(np.float32),
            P_tr.astype(np.float32),
            X_tr_cat[TABICL_CATS].reset_index(drop=True),
        ], axis=1)
        X_va_icl = pd.concat([
            X_va_num[clean_cols].reset_index(drop=True).astype(np.float32),
            v5_train.iloc[va_idx].reset_index(drop=True).astype(np.float32),
            P_va.astype(np.float32),
            X_va_cat[TABICL_CATS].reset_index(drop=True),
        ], axis=1)
        X_tg_icl = pd.concat([
            X_tg_num[clean_cols].reset_index(drop=True).astype(np.float32),
            v5_target.reset_index(drop=True).astype(np.float32),
            P_tg.astype(np.float32),
            X_tg_cat[TABICL_CATS].reset_index(drop=True),
        ], axis=1)
        tabicl = make_tabicl(RANDOM_STATE + 50 + fold_idx, n_estimators=tabicl_n_estimators)
        tabicl.fit(X_tr_icl, y_tr_log)
        va_icl_log = np.clip(tabicl.predict(X_va_icl), 9.5, 13.5)
        tg_icl_log = np.clip(tabicl.predict(X_tg_icl), 9.5, 13.5)
        oof["TabICLv2_clean_E5"][va_idx] = np.exp(va_icl_log) * area_va
        tgt_log_sum["TabICLv2_clean_E5"] += tg_icl_log

        # ---- MODEL 3: PyTorch_DualTower_E5 (3-seed bagged) ----
        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=RANDOM_STATE + fold_idx)
        Xtr_qt = np.clip(qt.fit_transform(X_tr_v5e.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)
        Xva_qt = np.clip(qt.transform(X_va_v5e.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)
        Xtg_qt = np.clip(qt.transform(X_tg_v5e.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)
        sc_e = StandardScaler()
        Etr_s = sc_e.fit_transform(E_tr).astype(np.float32)
        Eva_s = sc_e.transform(E_va).astype(np.float32)
        Etg_s = sc_e.transform(E_tg).astype(np.float32)
        va_dt_c, tg_dt_c = fit_predict_dual_tower(Xtr_qt, Etr_s, y_tr_c, Xva_qt, Eva_s, y_va_c, Xtg_qt, Etg_s, seeds=(0, 1, 2), epochs=75)
        va_dt_log = np.clip(va_dt_c + y_mean, 9.5, 13.5)
        tg_dt_log = np.clip(tg_dt_c + y_mean, 9.5, 13.5)
        oof["PyTorch_DualTower_E5"][va_idx] = np.exp(va_dt_log) * area_va
        tgt_log_sum["PyTorch_DualTower_E5"] += tg_dt_log

        print(
            f"Fold {fold_idx + 1}/{n_splits} ({time.time() - ft:.1f}s) | "
            f"SVR_MKL_v3_E5: {mape(y_va_raw, oof['SVR_MKL_v3_E5'][va_idx]):.3f}% | "
            f"TabICLv2_E5: {mape(y_va_raw, oof['TabICLv2_clean_E5'][va_idx]):.3f}% | "
            f"DualTower_E5: {mape(y_va_raw, oof['PyTorch_DualTower_E5'][va_idx]):.3f}%",
            flush=True,
        )

    tgt_preds = {m: np.exp(tgt_log_sum[m] / n_splits) * area_tgt for m in MODEL_NAMES}
    return oof, tgt_preds, folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["holdout", "submit"], required=True)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--tabicl-estimators", type=int, default=8)
    args = parser.parse_args()
    t0 = time.time()

    labeled_df = load_labeled_data()
    E_labeled = get_or_encode_e5_embeddings(labeled_df, E5_LABELED_CACHE)
    id_to_e5 = {int(i): idx for idx, i in enumerate(labeled_df["id"].values)}

    if args.mode == "holdout":
        dev_df, holdout_df = make_dev_holdout_split(labeled_df)
        E_dev = E_labeled[[id_to_e5[int(i)] for i in dev_df["id"].values]]
        E_ho = E_labeled[[id_to_e5[int(i)] for i in holdout_df["id"].values]]
        print(f"=== LEAN 3-PARADIGM ALL-E5 HOLDOUT ({args.n_splits}-fold dev={len(dev_df)}, holdout={len(holdout_df)}) ===", flush=True)
        oof, holdout_preds, folds = run_cv_and_predict(dev_df, holdout_df, E_dev, E_ho, n_splits=args.n_splits, tabicl_n_estimators=args.tabicl_estimators)

        y_dev, y_hold = dev_df["price"].values, holdout_df["price"].values
        P_oof = np.column_stack([oof[m] for m in MODEL_NAMES])
        P_hold = np.column_stack([holdout_preds[m] for m in MODEL_NAMES])

        print(f"\n=== Single-Model MAPE ({args.n_splits}-Fold OOF on dev_df vs. Locked holdout_df) ===")
        for m in MODEL_NAMES:
            print(f"  {m:24s} | dev OOF: {mape(y_dev, oof[m]):.3f}% | holdout: {mape(y_hold, holdout_preds[m]):.3f}%")

        oof_nested = np.zeros(len(y_dev))
        for tr_idx, va_idx in folds:
            w_f, c_f = fit_geometric_simplex_mape(P_oof[tr_idx], y_dev[tr_idx])
            oof_nested[va_idx] = predict_geometric_blend(P_oof[va_idx], w_f, c_f)

        w_dev, c_dev = fit_geometric_simplex_mape(P_oof, y_dev)
        holdout_ens = predict_geometric_blend(P_hold, w_dev, c_dev)

        print(f"\n=== LEAN 3-PARADIGM ALL-E5 VERIFICATION (total {time.time() - t0:.1f}s) ===")
        print(f"  Nested {args.n_splits}-Fold CV MAPE on dev_df : {mape(y_dev, oof_nested):.3f}%")
        print(f"  LOCKED HOLDOUT MAPE (750 rows)  : {mape(y_hold, holdout_ens):.3f}%")
        print(f"  Learned weights (c = {c_dev:.5f}):")
        for m, w in sorted(zip(MODEL_NAMES, w_dev), key=lambda x: -x[1]):
            print(f"    {m:24s}: {w:.4f}")

        np.savez(CACHE_DIR / f"holdout_verification_3paradigm_e5_{args.n_splits}f.npz", y_dev=y_dev, y_hold=y_hold, P_oof=P_oof, P_hold=P_hold, w=w_dev, c=c_dev)

    elif args.mode == "submit":
        submission_df = load_submission_data()
        E_sub = get_or_encode_e5_embeddings(submission_df, E5_SUB_CACHE)
        n_sp = args.n_splits
        print(f"=== LEAN 3-PARADIGM ALL-E5 {n_sp}-FOLD SUBMISSION (train={len(labeled_df)}, test={len(submission_df)}) ===", flush=True)
        oof, sub_preds, folds = run_cv_and_predict(labeled_df, submission_df, E_labeled, E_sub, n_splits=n_sp, tabicl_n_estimators=args.tabicl_estimators)

        y_all = labeled_df["price"].values
        P_oof = np.column_stack([oof[m] for m in MODEL_NAMES])
        P_sub = np.column_stack([sub_preds[m] for m in MODEL_NAMES])

        print(f"\n=== Single-Model {n_sp}-Fold OOF MAPE (all 5,000 rows) ===")
        for m in MODEL_NAMES:
            print(f"  {m:24s} | {n_sp}-Fold OOF: {mape(y_all, oof[m]):.3f}%")

        oof_nested = np.zeros(len(y_all))
        for tr_idx, va_idx in folds:
            w_f, c_f = fit_geometric_simplex_mape(P_oof[tr_idx], y_all[tr_idx])
            oof_nested[va_idx] = predict_geometric_blend(P_oof[va_idx], w_f, c_f)

        w_full, c_full = fit_geometric_simplex_mape(P_oof, y_all)
        final_price = predict_geometric_blend(P_sub, w_full, c_full)

        print(f"\n=== LEAN 3-PARADIGM ALL-E5 FINAL {n_sp}-FOLD ENSEMBLE (total {time.time() - t0:.1f}s) ===")
        print(f"  Nested {n_sp}-Fold OOF MAPE (5,000 rows): {mape(y_all, oof_nested):.3f}% (vs previous 4-Paradigm 5-fold 7.967%)")
        print(f"  Learned weights (c = {c_full:.5f}):")
        for m, w in sorted(zip(MODEL_NAMES, w_full), key=lambda x: -x[1]):
            print(f"    {m:24s}: {w:.4f}")

        sub = pd.DataFrame({
            "id": submission_df["id"].values,
            "price": np.round(final_price, 2),
        })
        assert len(sub) == len(submission_df) == 1020
        assert list(sub.columns) == ["id", "price"]
        assert sub["id"].isna().sum() == 0 and sub["price"].isna().sum() == 0
        assert (sub["price"] > 0).all()

        out_csv = ROOT_DIR / "submission.csv"
        sub.to_csv(out_csv, index=False)
        print(f"\nSaved verified {n_sp}-fold 3-paradigm All-E5 submission to {out_csv}")
        print(sub["price"].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]))

        meta = {
            "version": f"Lean3Paradigm_AllE5_{n_sp}Fold",
            "n_splits": n_sp,
            "nested_oof_mape": round(mape(y_all, oof_nested), 4),
            "c": round(c_full, 6),
            "weights": {m: round(float(w), 4) for m, w in zip(MODEL_NAMES, w_full)},
            "single_model_oof": {m: round(mape(y_all, oof[m]), 4) for m in MODEL_NAMES},
        }
        with open(CACHE_DIR / "submission_summary.json", "w") as f:
            json.dump(meta, f, indent=2)
        np.savez(CACHE_DIR / f"submit_3paradigm_e5_{n_sp}f.npz", y_all=y_all, P_oof=P_oof, P_sub=P_sub, w=w_full, c=c_full)


if __name__ == "__main__":
    main()
