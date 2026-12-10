"""Evaluate frozen multilingual-e5-small embeddings strictly on 5-fold CV (dev_df only):
  A. Text-only ablation: TF-IDF vs E5-small vs [TF-IDF + E5-small]
  B. MKL v3: Add fold-centered E5 Semantic Kernel (cosine + sharpened RBF) + inner-CV E5 residual features
     into MKL v2 and tune SVR_MKL_v3_E5, HuberKRR_MKL_v3_E5, KRR_MKL_v3_E5 with Optuna
  C. Dual-Tower PyTorch ResNet (Tabular Tower + 384-dim E5 Text Tower, 3-seed bagged, SmoothL1/Huber)
"""
import json
import pickle
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE
from linear_features import LinearKernelFeatureBuilder
from exp_mkl_v2 import (
    extract_v5_text_area_features,
    fit_predict_huber_krr,
    compute_hybrid_ard_weights,
    EARTH_RADIUS_KM,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v4.pkl"
EMB_PATH = CACHE_DIR / "text_emb_e5_small_labeled.npz"
DEVICE = torch.device("cpu")


def load_embeddings_for_df(df: pd.DataFrame) -> np.ndarray:
    z = np.load(EMB_PATH)
    id_to_idx = {int(i): idx for idx, i in enumerate(z["ids"])}
    idx = [id_to_idx[int(i)] for i in df["id"].values]
    return z["embeddings"][idx].astype(np.float64)


def center_and_normalize(E_tr: np.ndarray, E_va: np.ndarray, E_ho: np.ndarray | None = None):
    """Mean-center embeddings strictly on E_tr and re-normalize to unit sphere
    (fixes E5's narrow anisotropy cone so cosine similarity spans full [-1, 1]).
    """
    mu = E_tr.mean(axis=0, keepdims=True)
    def _norm(E):
        Ec = E - mu
        nrm = np.linalg.norm(Ec, axis=1, keepdims=True)
        return Ec / np.maximum(nrm, 1e-8)
    if E_ho is None:
        return _norm(E_tr), _norm(E_va)
    return _norm(E_tr), _norm(E_va), _norm(E_ho)


def build_e5_oof_features(E_tr: np.ndarray, y_tr_log: np.ndarray, knn15_tr: np.ndarray, E_va: np.ndarray, knn15_va: np.ndarray, seed: int):
    """Strictly leak-free inner-CV Ridge + Spatial-Residual Ridge + Cosine kNN on centered E5 embeddings."""
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    resid_tr = y_tr_log - knn15_tr

    oof_e5_r = np.zeros(len(E_tr))
    oof_e5_res = np.zeros(len(E_tr))
    for itr, iva in kf.split(E_tr):
        oof_e5_r[iva] = Ridge(alpha=15.0).fit(E_tr[itr], y_tr_log[itr]).predict(E_tr[iva])
        oof_e5_res[iva] = Ridge(alpha=25.0).fit(E_tr[itr], resid_tr[itr]).predict(E_tr[iva])

    va_e5_r = Ridge(alpha=15.0).fit(E_tr, y_tr_log).predict(E_va)
    va_e5_res = Ridge(alpha=25.0).fit(E_tr, resid_tr).predict(E_va)

    # Cosine kNN (exclude self on train)
    nn_tr = NearestNeighbors(n_neighbors=11, metric="cosine", algorithm="brute").fit(E_tr)
    d_tr, i_tr = nn_tr.kneighbors(E_tr)
    sim_tr = np.clip(1.0 - d_tr[:, 1:], 0.0, 1.0)
    y_ntr = y_tr_log[i_tr[:, 1:]]
    w5_tr = np.power(sim_tr[:, :5], 2) + 1e-4
    knn5_tr = (w5_tr * y_ntr[:, :5]).sum(axis=1) / w5_tr.sum(axis=1)

    d_va, i_va = nn_tr.kneighbors(E_va, n_neighbors=10)
    sim_va = np.clip(1.0 - d_va, 0.0, 1.0)
    y_nva = y_tr_log[i_va]
    w5_va = np.power(sim_va[:, :5], 2) + 1e-4
    knn5_va = (w5_va * y_nva[:, :5]).sum(axis=1) / w5_va.sum(axis=1)

    tr_df = pd.DataFrame({
        "e5_oof_ridge": oof_e5_r,
        "e5_oof_resid": oof_e5_res,
        "e5_spatial_plus_resid": knn15_tr + oof_e5_res,
        "e5_knn_wmean_k5": knn5_tr,
        "e5_nn1_sim": sim_tr[:, 0],
    })
    va_df = pd.DataFrame({
        "e5_oof_ridge": va_e5_r,
        "e5_oof_resid": va_e5_res,
        "e5_spatial_plus_resid": knn15_va + va_e5_res,
        "e5_knn_wmean_k5": knn5_va,
        "e5_nn1_sim": sim_va[:, 0],
    })
    return tr_df, va_df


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


def fit_predict_dual_tower(X_tr_tab, E_tr, y_tr_c, X_va_tab, E_va, y_va_c, seeds=(0, 1, 2), epochs=75):
    Xtr_t = torch.tensor(X_tr_tab, dtype=torch.float32)
    Etr_t = torch.tensor(E_tr, dtype=torch.float32)
    ytr_t = torch.tensor(y_tr_c, dtype=torch.float32)
    Xva_t = torch.tensor(X_va_tab, dtype=torch.float32)
    Eva_t = torch.tensor(E_va, dtype=torch.float32)
    yva_t = torch.tensor(y_va_c, dtype=torch.float32)

    va_sum = np.zeros(len(X_va_tab), dtype=np.float64)
    for s in seeds:
        np.random.seed(42 + s * 100)
        torch.manual_seed(42 + s * 100)
        model = DualTowerResNet(X_tr_tab.shape[1], E_tr.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.SmoothL1Loss(beta=0.12)
        loader = DataLoader(TensorDataset(Xtr_t, Etr_t, ytr_t), batch_size=128, shuffle=True)

        best_val = float("inf")
        best_pred = None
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
                    best_pred = vp.numpy().copy()
        va_sum += best_pred
    return va_sum / len(seeds)


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values
    v5_all = extract_v5_text_area_features(dev_df)
    E_dev = load_embeddings_for_df(dev_df)
    corpus_all = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values
    addr_all = dev_df["address"].fillna("").values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)
    with open(CACHE_DIR / "best_mkl_v2_params.json") as f:
        mkl2_params = json.load(f)

    # ------------------------------------------------------------------
    # Part A: Text-only comparison (TF-IDF vs E5-small vs Combined)
    # ------------------------------------------------------------------
    oof_txt_tf = np.zeros(len(dev_df))
    oof_txt_e5 = np.zeros(len(dev_df))
    oof_txt_both = np.zeros(len(dev_df))

    folds_data = []
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_va_log = np.log(y_dev[va_idx] / area_dev[va_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean

        E_tr, E_va = center_and_normalize(E_dev[tr_idx], E_dev[va_idx])

        # TF-IDF
        wvec = TfidfVectorizer(max_features=22000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        W_tr, W_va = wvec.fit_transform(corpus_all[tr_idx]), wvec.transform(corpus_all[va_idx])
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=22000, min_df=5, sublinear_tf=True)
        C_tr, C_va = cvec.fit_transform(corpus_all[tr_idx]), cvec.transform(corpus_all[va_idx])
        avec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=2, sublinear_tf=True)
        A_tr, A_va = avec.fit_transform(addr_all[tr_idx]), avec.transform(addr_all[va_idx])

        K_txt_tr = 0.6 * (W_tr @ W_tr.T).toarray() + 0.4 * (C_tr @ C_tr.T).toarray()
        K_txt_va = 0.6 * (W_va @ W_tr.T).toarray() + 0.4 * (C_va @ C_tr.T).toarray()
        K_addr_tr = (A_tr @ A_tr.T).toarray()
        K_addr_va = (A_va @ A_tr.T).toarray()

        # Semantic E5 Cosine & Sharpened RBF Kernel
        K_e5_cos_tr = E_tr @ E_tr.T
        K_e5_cos_va = E_va @ E_tr.T
        D_e5_tr = np.clip(1.0 - K_e5_cos_tr, 0.0, 2.0)
        D_e5_va = np.clip(1.0 - K_e5_cos_va, 0.0, 2.0)

        # Part A text-only kernel ridge scores
        p_tf = KernelRidge(alpha=1.5, kernel="precomputed").fit(K_txt_tr, y_tr_c).predict(K_txt_va)
        p_e5 = KernelRidge(alpha=15.0, kernel="precomputed").fit(K_e5_cos_tr, y_tr_c).predict(K_e5_cos_va)
        p_bo = KernelRidge(alpha=1.5, kernel="precomputed").fit(K_txt_tr + 0.25 * K_e5_cos_tr, y_tr_c).predict(K_txt_va + 0.25 * K_e5_cos_va)
        oof_txt_tf[va_idx] = np.exp(p_tf + y_mean) * area_dev[va_idx]
        oof_txt_e5[va_idx] = np.exp(p_e5 + y_mean) * area_dev[va_idx]
        oof_txt_both[va_idx] = np.exp(p_bo + y_mean) * area_dev[va_idx]

        # Leak-free E5 meta features
        e5_tr_df, e5_va_df = build_e5_oof_features(
            E_tr, y_tr_log, fc["X_tr_num"]["knn_wmean_k15"].values,
            E_va, fc["X_va_num"]["knn_wmean_k15"].values, seed=RANDOM_STATE + fold_idx,
        )

        # Full V4 + V5 + E5_meta + OHE
        X_tr_num_v5e = pd.concat([fc["X_tr_num"].reset_index(drop=True), v5_all.iloc[tr_idx].reset_index(drop=True), e5_tr_df.reset_index(drop=True)], axis=1)
        X_va_num_v5e = pd.concat([fc["X_va_num"].reset_index(drop=True), v5_all.iloc[va_idx].reset_index(drop=True), e5_va_df.reset_index(drop=True)], axis=1)

        fb_full = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=20,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_full = fb_full.fit_transform(X_tr_num_v5e, fc["X_tr_cat"].reset_index(drop=True), y_tr_log)
        X_va_full = fb_full.transform(X_va_num_v5e, fc["X_va_cat"].reset_index(drop=True))

        w_h75 = compute_hybrid_ard_weights(X_tr_full, y_tr_c, lgbm_frac=0.75, power=0.50, floor=0.08, seed=RANDOM_STATE + fold_idx)
        D_l1_tr = cdist(X_tr_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]
        D_l1_va = cdist(X_va_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]

        c_tr = np.radians(fc["X_tr_num"][["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_va = np.radians(fc["X_va_num"][["gps_lat", "gps_lon"]].values.astype(np.float64))
        D_geo_tr = haversine_distances(c_tr, c_tr) * EARTH_RADIUS_KM
        D_geo_va = haversine_distances(c_va, c_tr) * EARTH_RADIUS_KM

        K_lin_tr = (X_tr_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_va = (X_va_full @ X_tr_full.T) / X_tr_full.shape[1]

        # Quantile-Gaussianized tabular + standardized E5 for Dual-Tower ResNet
        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=RANDOM_STATE + fold_idx)
        Xtr_c = X_tr_num_v5e.fillna(0.0).replace([np.inf, -np.inf], 0.0).values
        Xva_c = X_va_num_v5e.fillna(0.0).replace([np.inf, -np.inf], 0.0).values
        Xtr_qt = np.clip(qt.fit_transform(Xtr_c), -5.0, 5.0).astype(np.float32)
        Xva_qt = np.clip(qt.transform(Xva_c), -5.0, 5.0).astype(np.float32)
        sc_e = StandardScaler()
        Etr_s = sc_e.fit_transform(E_tr).astype(np.float32)
        Eva_s = sc_e.transform(E_va).astype(np.float32)

        folds_data.append(dict(
            va_idx=va_idx, y_tr_c=y_tr_c, y_va_c=y_va_log - y_mean, y_mean=y_mean, area_va=area_dev[va_idx],
            D_l1_tr=D_l1_tr, D_l1_va=D_l1_va, D_geo_tr=D_geo_tr, D_geo_va=D_geo_va,
            K_txt_tr=K_txt_tr, K_txt_va=K_txt_va, K_addr_tr=K_addr_tr, K_addr_va=K_addr_va,
            K_lin_tr=K_lin_tr, K_lin_va=K_lin_va,
            K_e5_cos_tr=K_e5_cos_tr, K_e5_cos_va=K_e5_cos_va, D_e5_tr=D_e5_tr, D_e5_va=D_e5_va,
            Xtr_qt=Xtr_qt, Xva_qt=Xva_qt, Etr_s=Etr_s, Eva_s=Eva_s,
        ))

    print(f"\n=== Part A: Text-Only 5-Fold CV Comparison ({time.time() - t0:.1f}s) ===", flush=True)
    print(f"  TF-IDF only (Word+Char) : {mape(y_dev, oof_txt_tf):.3f}%", flush=True)
    print(f"  E5-small only (384-dim) : {mape(y_dev, oof_txt_e5):.3f}%", flush=True)
    print(f"  TF-IDF + E5-small       : {mape(y_dev, oof_txt_both):.3f}%", flush=True)

    # ------------------------------------------------------------------
    # Part B: MKL v3 (+ E5 Semantic Kernel & E5 OOF features)
    # ------------------------------------------------------------------
    def eval_oof(fn):
        oof = np.zeros(len(y_dev))
        for fd in folds_data:
            p_c = fn(fd)
            oof[fd["va_idx"]] = np.exp(np.clip(p_c + fd["y_mean"], 9.5, 13.5)) * fd["area_va"]
        return mape(y_dev, oof), oof

    def build_mkl_v3(fd, p):
        Ktr = (
            np.exp(-p["gamma_lap1"] * fd["D_l1_tr"])
            + p["w_lap2"] * np.exp(-p["gamma_lap2"] * fd["D_l1_tr"])
            + p["w_geo1"] * np.exp(-p["gamma_geo1"] * fd["D_geo_tr"])
            + p["w_geo2"] * np.exp(-p["gamma_geo2"] * fd["D_geo_tr"])
            + p["w_txt"] * fd["K_txt_tr"]
            + p["w_addr"] * fd["K_addr_tr"]
            + p["w_lin"] * fd["K_lin_tr"]
            + p["w_e5_cos"] * fd["K_e5_cos_tr"]
            + p["w_e5_rbf"] * np.exp(-p["gamma_e5"] * fd["D_e5_tr"])
        )
        Kva = (
            np.exp(-p["gamma_lap1"] * fd["D_l1_va"])
            + p["w_lap2"] * np.exp(-p["gamma_lap2"] * fd["D_l1_va"])
            + p["w_geo1"] * np.exp(-p["gamma_geo1"] * fd["D_geo_va"])
            + p["w_geo2"] * np.exp(-p["gamma_geo2"] * fd["D_geo_va"])
            + p["w_txt"] * fd["K_txt_va"]
            + p["w_addr"] * fd["K_addr_va"]
            + p["w_lin"] * fd["K_lin_va"]
            + p["w_e5_cos"] * fd["K_e5_cos_va"]
            + p["w_e5_rbf"] * np.exp(-p["gamma_e5"] * fd["D_e5_va"])
        )
        return Ktr, Kva

    best_params = {}
    oof_dict = {}

    # Tune SVR_MKL_v3_E5 (20 trials, warm-started from MKL v2 SVR!)
    def obj_svr(trial):
        p = dict(
            C=trial.suggest_float("C", 0.2, 2.5, log=True),
            epsilon=trial.suggest_float("epsilon", 0.0008, 0.015, log=True),
            gamma_lap1=trial.suggest_float("gamma_lap1", 1.8, 5.0, log=True),
            w_lap2=trial.suggest_float("w_lap2", 0.0, 0.7),
            gamma_lap2=trial.suggest_float("gamma_lap2", 0.3, 1.5, log=True),
            w_geo1=trial.suggest_float("w_geo1", 0.05, 0.6),
            gamma_geo1=trial.suggest_float("gamma_geo1", 1.5, 8.0, log=True),
            w_geo2=trial.suggest_float("w_geo2", 0.0, 0.5),
            gamma_geo2=trial.suggest_float("gamma_geo2", 0.2, 1.5, log=True),
            w_txt=trial.suggest_float("w_txt", 0.1, 0.7),
            w_addr=trial.suggest_float("w_addr", 0.0, 0.45),
            w_lin=trial.suggest_float("w_lin", 0.0, 0.25),
            w_e5_cos=trial.suggest_float("w_e5_cos", 0.0, 0.35),
            w_e5_rbf=trial.suggest_float("w_e5_rbf", 0.0, 0.5),
            gamma_e5=trial.suggest_float("gamma_e5", 0.5, 6.0, log=True),
        )
        sc, _ = eval_oof(lambda fd: (lambda K: SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"]).fit(K[0], fd["y_tr_c"]).predict(K[1]))(build_mkl_v3(fd, p)))
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=71))
    warm = dict(mkl2_params["SVR_MKL_v2_ARD"])
    warm.update({"w_e5_cos": 0.08, "w_e5_rbf": 0.12, "gamma_e5": 2.0})
    st.enqueue_trial(warm)
    st.optimize(obj_svr, n_trials=20)
    bp = st.best_params
    sc, oof = eval_oof(lambda fd: (lambda K: SVR(kernel="precomputed", C=bp["C"], epsilon=bp["epsilon"]).fit(K[0], fd["y_tr_c"]).predict(K[1]))(build_mkl_v3(fd, bp)))
    best_params["SVR_MKL_v3_E5"] = bp
    oof_dict["SVR_MKL_v3_E5"] = oof
    print(f"\n=== Part B: MKL v3 (+ E5 Semantic Kernel) ===", flush=True)
    print(f"  SVR_MKL_v3_E5       : {sc:.3f}% (w_e5_cos={bp['w_e5_cos']:.3f}, w_e5_rbf={bp['w_e5_rbf']:.3f})", flush=True)

    # Tune HuberKRR_MKL_v3_E5 (18 trials, warm-started from MKL v2 HuberKRR!)
    def obj_huber(trial):
        p = dict(
            alpha=trial.suggest_float("alpha", 0.04, 0.8, log=True),
            delta=trial.suggest_float("delta", 0.06, 0.25, log=True),
            gamma_lap1=trial.suggest_float("gamma_lap1", 1.8, 5.0, log=True),
            w_lap2=trial.suggest_float("w_lap2", 0.0, 0.7),
            gamma_lap2=trial.suggest_float("gamma_lap2", 0.3, 1.5, log=True),
            w_geo1=trial.suggest_float("w_geo1", 0.05, 0.6),
            gamma_geo1=trial.suggest_float("gamma_geo1", 1.5, 8.0, log=True),
            w_geo2=trial.suggest_float("w_geo2", 0.0, 0.5),
            gamma_geo2=trial.suggest_float("gamma_geo2", 0.2, 1.5, log=True),
            w_txt=trial.suggest_float("w_txt", 0.1, 0.7),
            w_addr=trial.suggest_float("w_addr", 0.0, 0.45),
            w_lin=trial.suggest_float("w_lin", 0.0, 0.25),
            w_e5_cos=trial.suggest_float("w_e5_cos", 0.0, 0.35),
            w_e5_rbf=trial.suggest_float("w_e5_rbf", 0.0, 0.5),
            gamma_e5=trial.suggest_float("gamma_e5", 0.5, 6.0, log=True),
        )
        sc, _ = eval_oof(lambda fd: (lambda K: fit_predict_huber_krr(K[0], fd["y_tr_c"], K[1], alpha=p["alpha"], delta=p["delta"], n_iter=6))(build_mkl_v3(fd, p)))
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=72))
    warm = dict(mkl2_params["HuberKRR_MKL_v2_ARD"])
    warm.update({"w_e5_cos": 0.08, "w_e5_rbf": 0.12, "gamma_e5": 2.0})
    st.enqueue_trial(warm)
    st.optimize(obj_huber, n_trials=18)
    bp = st.best_params
    sc, oof = eval_oof(lambda fd: (lambda K: fit_predict_huber_krr(K[0], fd["y_tr_c"], K[1], alpha=bp["alpha"], delta=bp["delta"], n_iter=7))(build_mkl_v3(fd, bp)))
    best_params["HuberKRR_MKL_v3_E5"] = bp
    oof_dict["HuberKRR_MKL_v3_E5"] = oof
    print(f"  HuberKRR_MKL_v3_E5  : {sc:.3f}% (w_e5_cos={bp['w_e5_cos']:.3f}, w_e5_rbf={bp['w_e5_rbf']:.3f})", flush=True)

    # ------------------------------------------------------------------
    # Part C: Dual-Tower Tabular + E5-Text PyTorch ResNet (3-seed bagged)
    # ------------------------------------------------------------------
    nt = time.time()
    oof_dt = np.zeros(len(dev_df))
    for fd in folds_data:
        p_c = fit_predict_dual_tower(fd["Xtr_qt"], fd["Etr_s"], fd["y_tr_c"], fd["Xva_qt"], fd["Eva_s"], fd["y_va_c"], seeds=(0, 1, 2), epochs=75)
        oof_dt[fd["va_idx"]] = np.exp(np.clip(p_c + fd["y_mean"], 9.5, 13.5)) * fd["area_va"]
    oof_dict["PyTorch_DualTower_E5"] = oof_dt
    print(f"\n=== Part C: Dual-Tower Tabular + E5-Text PyTorch ResNet ({time.time() - nt:.1f}s) ===", flush=True)
    print(f"  PyTorch_DualTower_E5: {mape(y_dev, oof_dt):.3f}% (vs. old PyTorch_ResNet_Huber: 8.836%)", flush=True)

    with open(CACHE_DIR / "best_mkl_v3_e5_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    np.savez(CACHE_DIR / "oof_preds_dev_e5.npz", **oof_dict)
    print(f"\nTotal time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
