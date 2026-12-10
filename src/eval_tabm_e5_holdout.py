"""TabM (ICLR 2025 BatchEnsemble MLP + Periodic Numerical Embeddings + Frozen E5-small Dual-Tower)
evaluated strictly zero-leakage on 5-fold CV (dev_df, 4,250 rows) and Locked Holdout (750 rows).

Uses all winning tricks:
  - RichFeatureBuilderV2 (V4) + V5 text-area features + 5 inner-CV E5 meta + 12 E5 PCA + fold-centered 384d E5
  - QuantileTransformer(normal) for tabular + StandardScaler for fold-centered E5
  - Learnable Periodic Embeddings (PLR) on tabular features
  - TabM-mini BatchEnsemble (k=16 parallel sub-models, per-member loss during training, mean at inference)
  - SmoothL1Loss (beta=0.12) + AdamW + CosineAnnealingLR + 2-seed bagging (= 32 sub-models/fold)
"""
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
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from data import (
    load_labeled_data,
    make_dev_holdout_split,
    make_cv_folds,
    mape,
    RANDOM_STATE,
)
from features import RichFeatureBuilderV2
from pipeline import (
    get_or_encode_e5_embeddings,
    center_and_normalize_e5,
    build_e5_oof_features,
    fit_geometric_simplex_mape,
    predict_geometric_blend,
    E5_LABELED_CACHE,
    DEVICE,
)
from exp_mkl_v2 import extract_v5_text_area_features

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


class PeriodicEmbeddings(nn.Module):
    """Lightweight Periodic Numerical Embeddings (Gorishniy et al., NeurIPS 2022 / TabM 2025):
    maps each scalar feature x_j -> [sin(2*pi*c*x_j), cos(2*pi*c*x_j)] -> Linear -> SiLU.
    """
    def __init__(self, n_features: int, n_freqs: int = 8, out_per_feat: int = 4, sigma: float = 0.25):
        super().__init__()
        self.coeffs = nn.Parameter(torch.randn(n_features, n_freqs) * sigma)
        self.proj = nn.Linear(n_features * 2 * n_freqs, n_features * out_per_feat)
        self.norm = nn.LayerNorm(n_features * out_per_feat)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> (B, F, n_freqs)
        v = 2.0 * np.pi * x.unsqueeze(-1) * self.coeffs.unsqueeze(0)
        pe = torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)
        return self.act(self.norm(self.proj(pe)))


class TabMBlock(nn.Module):
    """TabM-mini BatchEnsemble block: k parallel sub-networks sharing weight W
    with per-member input scaling adapters r_m and independent biases.
    """
    def __init__(self, in_dim: int, out_dim: int, k: int = 16, dropout: float = 0.25):
        super().__init__()
        self.k = k
        self.r = nn.Parameter(torch.ones(k, in_dim) + 0.1 * torch.randn(k, in_dim))
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(k, out_dim))
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, k, in_dim)
        h = self.linear(x * self.r.unsqueeze(0)) + self.bias.unsqueeze(0)
        return self.drop(self.act(self.norm(h)))


class TabMDualTowerE5(nn.Module):
    def __init__(
        self,
        tab_dim: int,
        emb_dim: int = 384,
        k: int = 16,
        hidden_dim: int = 256,
        emb_hidden: int = 128,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.k = k
        # Periodic + raw linear projection for tabular tower
        self.plr = PeriodicEmbeddings(tab_dim, n_freqs=6, out_per_feat=2, sigma=0.20)
        plr_dim = tab_dim * 2
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim + plr_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        # Regularized E5 text embedding tower
        self.emb_proj = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(emb_dim, emb_hidden),
            nn.LayerNorm(emb_hidden),
            nn.SiLU(),
            nn.Dropout(0.35),
        )
        in_fused = hidden_dim + emb_hidden
        # 3 TabM-mini BatchEnsemble layers with residual skip on middle layer
        self.b1 = TabMBlock(in_fused, hidden_dim, k=k, dropout=dropout)
        self.b2 = TabMBlock(hidden_dim, hidden_dim, k=k, dropout=dropout)
        self.b3 = TabMBlock(hidden_dim, hidden_dim // 2, k=k, dropout=dropout * 0.5)
        # k independent scalar output heads
        self.head_w = nn.Parameter(torch.randn(k, hidden_dim // 2) * (1.0 / np.sqrt(hidden_dim // 2)))
        self.head_b = nn.Parameter(torch.zeros(k))

    def forward(self, x_tab: torch.Tensor, x_emb: torch.Tensor) -> torch.Tensor:
        ht = self.tab_proj(torch.cat([x_tab, self.plr(x_tab)], dim=-1))
        he = self.emb_proj(x_emb)
        h0 = torch.cat([ht, he], dim=-1).unsqueeze(1).expand(-1, self.k, -1)  # (B, k, in_fused)
        h = self.b1(h0)
        h = h + self.b2(h)
        h = self.b3(h)
        # (B, k)
        return (h * self.head_w.unsqueeze(0)).sum(dim=-1) + self.head_b.unsqueeze(0)


def fit_predict_tabm(Xtr, Etr, ytr_c, Xva, Eva, yva_c, Xho, Eho, seeds=(0, 1), epochs=65):
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Etr_t = torch.tensor(Etr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr_c, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Eva_t = torch.tensor(Eva, dtype=torch.float32)
    yva_t = torch.tensor(yva_c, dtype=torch.float32)
    Xho_t = torch.tensor(Xho, dtype=torch.float32)
    Eho_t = torch.tensor(Eho, dtype=torch.float32)

    va_sum = np.zeros(len(Xva), dtype=np.float64)
    ho_sum = np.zeros(len(Xho), dtype=np.float64)

    for s in seeds:
        np.random.seed(42 + s * 100)
        torch.manual_seed(42 + s * 100)
        model = TabMDualTowerE5(Xtr.shape[1], Etr.shape[1], k=16, hidden_dim=256, emb_hidden=128, dropout=0.25).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.0e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.SmoothL1Loss(beta=0.12)
        loader = DataLoader(TensorDataset(Xtr_t, Etr_t, ytr_t), batch_size=128, shuffle=True)

        best_val = float("inf")
        best_va, best_ho = None, None
        for _ in range(epochs):
            model.train()
            for bt, be, by in loader:
                opt.zero_grad()
                preds_k = model(bt, be)  # (B, k)
                # TabM key: mean of per-member losses, NOT loss of mean!
                loss = loss_fn(preds_k, by.unsqueeze(1).expand_as(preds_k))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vp = model(Xva_t, Eva_t).mean(dim=1)
                vl = float(torch.mean(torch.abs(vp - yva_t)).item())
                if vl < best_val:
                    best_val = vl
                    best_va = vp.numpy().copy()
                    best_ho = model(Xho_t, Eho_t).mean(dim=1).numpy().copy()

        va_sum += best_va
        ho_sum += best_ho

    return va_sum / len(seeds), ho_sum / len(seeds)


def main():
    t0 = time.time()
    labeled_df = load_labeled_data()
    dev_df, holdout_df = make_dev_holdout_split(labeled_df)
    folds = make_cv_folds(dev_df, n_splits=5, random_state=RANDOM_STATE)

    y_dev, area_dev = dev_df["price"].values, dev_df["area"].values
    y_ho, area_ho = holdout_df["price"].values, holdout_df["area"].values

    v5_dev = extract_v5_text_area_features(dev_df)
    v5_ho = extract_v5_text_area_features(holdout_df)

    E_labeled = get_or_encode_e5_embeddings(labeled_df, E5_LABELED_CACHE)
    id_to_e5 = {int(i): idx for idx, i in enumerate(labeled_df["id"].values)}
    E_dev = E_labeled[[id_to_e5[int(i)] for i in dev_df["id"].values]]
    E_ho = E_labeled[[id_to_e5[int(i)] for i in holdout_df["id"].values]]

    oof_tabm = np.zeros(len(dev_df))
    ho_log_sum = np.zeros(len(holdout_df))

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ft = time.time()
        fold_train = dev_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = dev_df.iloc[va_idx].reset_index(drop=True)

        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_va_log = np.log(y_dev[va_idx] / area_dev[va_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c, y_va_c = y_tr_log - y_mean, y_va_log - y_mean

        fb = RichFeatureBuilderV2(random_state=RANDOM_STATE + fold_idx)
        X_tr_num, _ = fb.fit_transform_train(fold_train, fold_train["price"])
        X_va_num, _ = fb.transform(fold_val)
        X_ho_num, _ = fb.transform(holdout_df)

        E_tr, E_va, E_ho_c = center_and_normalize_e5(E_dev[tr_idx], E_dev[va_idx], E_ho)
        pca = PCA(n_components=12, random_state=RANDOM_STATE + fold_idx)
        pca_cols = [f"e5_pca_{i}" for i in range(12)]
        P_tr = pd.DataFrame(pca.fit_transform(E_tr), columns=pca_cols)
        P_va = pd.DataFrame(pca.transform(E_va), columns=pca_cols)
        P_ho = pd.DataFrame(pca.transform(E_ho_c), columns=pca_cols)

        e5_tr_df, e5_va_df, e5_ho_df = build_e5_oof_features(
            E_tr, y_tr_log, X_tr_num["knn_wmean_k15"].values,
            E_va, X_va_num["knn_wmean_k15"].values,
            E_ho_c, X_ho_num["knn_wmean_k15"].values,
            seed=RANDOM_STATE + fold_idx,
        )

        X_tr_all = pd.concat([X_tr_num.reset_index(drop=True), v5_dev.iloc[tr_idx].reset_index(drop=True), e5_tr_df, P_tr], axis=1)
        X_va_all = pd.concat([X_va_num.reset_index(drop=True), v5_dev.iloc[va_idx].reset_index(drop=True), e5_va_df, P_va], axis=1)
        X_ho_all = pd.concat([X_ho_num.reset_index(drop=True), v5_ho.reset_index(drop=True), e5_ho_df, P_ho], axis=1)

        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=RANDOM_STATE + fold_idx)
        Xtr_qt = np.clip(qt.fit_transform(X_tr_all.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)
        Xva_qt = np.clip(qt.transform(X_va_all.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)
        Xho_qt = np.clip(qt.transform(X_ho_all.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)

        sc_e = StandardScaler()
        Etr_s = sc_e.fit_transform(E_tr).astype(np.float32)
        Eva_s = sc_e.transform(E_va).astype(np.float32)
        Eho_s = sc_e.transform(E_ho_c).astype(np.float32)

        va_c, ho_c = fit_predict_tabm(Xtr_qt, Etr_s, y_tr_c, Xva_qt, Eva_s, y_va_c, Xho_qt, Eho_s, seeds=(0, 1), epochs=65)
        oof_tabm[va_idx] = np.exp(np.clip(va_c + y_mean, 9.5, 13.5)) * area_dev[va_idx]
        ho_log_sum += np.clip(ho_c + y_mean, 9.5, 13.5)

        print(f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | TabM_DualTower_E5: {mape(y_dev[va_idx], oof_tabm[va_idx]):.3f}%", flush=True)

    ho_tabm = np.exp(ho_log_sum / 5.0) * area_ho
    res_c = minimize(lambda c: mape(y_dev, c[0] * oof_tabm), [0.99], method="Nelder-Mead")
    ho_tabm_cal = mape(y_ho, float(res_c.x[0]) * ho_tabm)

    np.savez(CACHE_DIR / "holdout_verification_tabm_e5.npz", oof_TabM_DualTower_E5=oof_tabm, ho_TabM_DualTower_E5=ho_tabm)

    e5 = dict(np.load(CACHE_DIR / "holdout_verification_e5.npz"))
    e5_gt = dict(np.load(CACHE_DIR / "holdout_verification_e5_gbdt_tabicl.npz"))

    print("\n================ TABM vs DUAL-TOWER RESNET (5-FOLD CV vs LOCKED HOLDOUT) ================")
    print(f"  PyTorch_DualTower_E5 : CV {mape(y_dev, e5['oof_PyTorch_DualTower_E5']):.3f}% | HO {mape(y_ho, e5['ho_PyTorch_DualTower_E5']):.3f}%")
    print(f"  TabM_DualTower_E5    : CV {mape(y_dev, oof_tabm):.3f}% | HO {mape(y_ho, ho_tabm):.3f}% (cal: {ho_tabm_cal:.3f}%)")

    oof_map = {
        "SVR_MKL_v3_E5": e5["oof_SVR_MKL_v3_E5"],
        "TabICLv2_clean_E5": e5_gt["oof_TabICLv2_clean_E5"],
        "PyTorch_DualTower_E5": e5["oof_PyTorch_DualTower_E5"],
        "TabM_DualTower_E5": oof_tabm,
    }
    ho_map = {
        "SVR_MKL_v3_E5": e5["ho_SVR_MKL_v3_E5"],
        "TabICLv2_clean_E5": e5_gt["ho_TabICLv2_clean_E5"],
        "PyTorch_DualTower_E5": e5["ho_PyTorch_DualTower_E5"],
        "TabM_DualTower_E5": ho_tabm,
    }

    def eval_ens(label, names):
        P_d = np.column_stack([oof_map[n] for n in names])
        P_h = np.column_stack([ho_map[n] for n in names])
        nest = np.zeros(len(y_dev))
        for tr_i, va_i in folds:
            w, c = fit_geometric_simplex_mape(P_d[tr_i], y_dev[tr_i])
            nest[va_i] = predict_geometric_blend(P_d[va_i], w, c)
        w, c = fit_geometric_simplex_mape(P_d, y_dev)
        ho_sc = mape(y_ho, predict_geometric_blend(P_h, w, c))
        w_str = ", ".join(f"{n.split('_')[0]}:{wt*100:.0f}%" for n, wt in zip(names, w) if wt >= 0.01)
        print(f"  {label:46s} | Nested CV: {mape(y_dev, nest):.3f}% | HO: {ho_sc:.3f}% | {w_str}")

    print("\n================ ENSEMBLE CHECK ================")
    eval_ens("1. Current Top-3 (SVR + TabICL + ResNet)", ["SVR_MKL_v3_E5", "TabICLv2_clean_E5", "PyTorch_DualTower_E5"])
    eval_ens("2. Swap ResNet -> TabM (SVR + TabICL + TabM)", ["SVR_MKL_v3_E5", "TabICLv2_clean_E5", "TabM_DualTower_E5"])
    eval_ens("3. Top-4 (SVR + TabICL + ResNet + TabM)", ["SVR_MKL_v3_E5", "TabICLv2_clean_E5", "PyTorch_DualTower_E5", "TabM_DualTower_E5"])
    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
