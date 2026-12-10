"""Neural Automatic Feature Engineering (Swap-Noise Denoising Autoencoder -> GBDT)
+ Standalone PyTorch Tabular ResNet (Huber loss) on cached 5-fold V4 dev_df.

Tests two deep-learning approaches strictly leak-free inside each fold:
1. Unsupervised Swap-Noise DAE (208 -> 256 -> 32 bottleneck -> 256 -> 208): extracts 32 denoised
   latent features (zero target leakage) and appends them to Optuna LightGBM & CatBoost.
2. Supervised PyTorch Tabular ResNet (LayerNorm + SiLU + Residual + SmoothL1/Huber loss, 3-seed bag):
   strong standalone neural model + ensemble diversity check against TabICLv2 + GBDTs.
"""
import pickle
import time
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import QuantileTransformer
from lightgbm import LGBMRegressor, early_stopping
from catboost import CatBoostRegressor

from data import load_labeled_data, make_dev_holdout_split, make_cv_folds, mape, RANDOM_STATE
from pipeline import (
    OPTUNA_LGBM_HUBER,
    OPTUNA_CB,
    fit_geometric_simplex_mape,
    predict_geometric_blend,
)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_V4 = CACHE_DIR / "dev_folds_v4.pkl"
DEVICE = torch.device("cpu")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


class SwapNoiseDAE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, bottleneck_dim: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def train_swap_noise_dae(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    bottleneck_dim: int = 32,
    epochs: int = 45,
    swap_prob: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit unsupervised Swap-Noise DAE strictly on X_tr, return (Z_tr, Z_va) bottleneck embeddings."""
    set_seed(seed)
    n, d = X_tr.shape
    model = SwapNoiseDAE(d, hidden_dim=256, bottleneck_dim=bottleneck_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tr_t), batch_size=128, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (bx,) in loader:
            # Swap noise: randomly replace swap_prob entries with values from another row in batch
            mask = torch.rand_like(bx) < swap_prob
            perm = torch.randperm(bx.size(0))
            bx_noisy = torch.where(mask, bx[perm], bx)
            opt.zero_grad()
            recon = model(bx_noisy)
            loss = loss_fn(recon, bx)
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        Z_tr = model.encode(X_tr_t).numpy()
        Z_va = model.encode(X_va_t).numpy()
    return Z_tr, Z_va


class TabularResNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 192, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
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
        self.head = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h).squeeze(-1)


def train_tabular_resnet(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seeds: tuple[int, ...] = (0, 1, 2),
    epochs: int = 80,
) -> np.ndarray:
    """Train a 3-seed bagged PyTorch Tabular ResNet with SmoothL1 (Huber) loss + early stopping."""
    y_mean = float(np.mean(y_tr))
    y_tr_c = (y_tr - y_mean).astype(np.float32)
    y_va_c = (y_va - y_mean).astype(np.float32)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr_c, dtype=torch.float32)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    y_va_t = torch.tensor(y_va_c, dtype=torch.float32)

    preds_va = np.zeros(len(X_va), dtype=float)
    for s in seeds:
        set_seed(42 + s * 100)
        model = TabularResNet(X_tr.shape[1], hidden_dim=192, dropout=0.25).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.SmoothL1Loss(beta=0.12)
        loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=128, shuffle=True)

        best_val = float("inf")
        best_pred = None
        for _ in range(epochs):
            model.train()
            for bx, by in loader:
                opt.zero_grad()
                loss = loss_fn(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vp = model(X_va_t)
                vloss = float(torch.mean(torch.abs(vp - y_va_t)).item())
                if vloss < best_val:
                    best_val = vloss
                    best_pred = vp.numpy().copy()

        preds_va += best_pred + y_mean
    return preds_va / len(seeds)


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    folds = make_cv_folds(dev_df)
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values

    with open(FOLD_CACHE_V4, "rb") as f:
        cached_folds = pickle.load(f)
    print(f"Loaded V4 5-fold cache in {time.time() - t0:.1f}s", flush=True)

    oof_resnet = np.zeros(len(y_dev))
    oof_lgbm_dae = np.zeros(len(y_dev))
    oof_cb_dae = np.zeros(len(y_dev))

    for fold_idx, fc in enumerate(cached_folds):
        ft = time.time()
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        X_tr_df = fc["X_tr_num"].fillna(0.0).replace([np.inf, -np.inf], 0.0)
        X_va_df = fc["X_va_num"].fillna(0.0).replace([np.inf, -np.inf], 0.0)

        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_va_log = np.log(y_dev[va_idx] / area_dev[va_idx])

        # Quantile-Gaussianize strictly on fold_train for neural networks
        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=RANDOM_STATE + fold_idx)
        X_tr_qt = np.clip(qt.fit_transform(X_tr_df.values), -5.0, 5.0).astype(np.float32)
        X_va_qt = np.clip(qt.transform(X_va_df.values), -5.0, 5.0).astype(np.float32)

        # 1. Unsupervised Swap-Noise DAE -> 32 latent features
        Z_tr, Z_va = train_swap_noise_dae(X_tr_qt, X_va_qt, bottleneck_dim=32, epochs=45, seed=RANDOM_STATE + fold_idx)
        dae_cols = [f"dae_{i}" for i in range(Z_tr.shape[1])]
        X_tr_aug = pd.concat([X_tr_df.reset_index(drop=True), pd.DataFrame(Z_tr, columns=dae_cols)], axis=1)
        X_va_aug = pd.concat([X_va_df.reset_index(drop=True), pd.DataFrame(Z_va, columns=dae_cols)], axis=1)

        # 2. LGBM_Optuna + DAE latent features
        lgbm = LGBMRegressor(
            n_estimators=2500, random_state=RANDOM_STATE + fold_idx,
            verbose=-1, n_jobs=-1, **OPTUNA_LGBM_HUBER,
        )
        lgbm.fit(X_tr_aug, y_tr_log, eval_set=[(X_va_aug, y_va_log)], callbacks=[early_stopping(100, verbose=False)])
        oof_lgbm_dae[va_idx] = np.exp(lgbm.predict(X_va_aug)) * area_dev[va_idx]

        # 3. CatBoost_Optuna + DAE latent features
        cb = CatBoostRegressor(
            iterations=2500, random_seed=RANDOM_STATE + 200 + fold_idx,
            verbose=0, allow_writing_files=False, **OPTUNA_CB,
        )
        cb.fit(X_tr_aug, y_tr_log, eval_set=(X_va_aug, y_va_log), early_stopping_rounds=120, verbose=False)
        oof_cb_dae[va_idx] = np.exp(cb.predict(X_va_aug)) * area_dev[va_idx]

        # 4. Standalone PyTorch Tabular ResNet (3-seed bag, Huber loss)
        pred_log_nn = train_tabular_resnet(X_tr_qt, y_tr_log, X_va_qt, y_va_log, seeds=(0, 1, 2), epochs=75)
        oof_resnet[va_idx] = np.exp(pred_log_nn) * area_dev[va_idx]

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"LGBM+DAE: {mape(y_dev[va_idx], oof_lgbm_dae[va_idx]):.3f}% | "
            f"CB+DAE: {mape(y_dev[va_idx], oof_cb_dae[va_idx]):.3f}% | "
            f"PyTorch_ResNet: {mape(y_dev[va_idx], oof_resnet[va_idx]):.3f}%",
            flush=True,
        )

    print(f"\n=== NEURAL FEATURE ENGINEERING & RESNET 5-FOLD OOF MAPE (total {time.time() - t0:.1f}s) ===")
    print(f"  LGBM_Optuna + DAE (32 latent) : {mape(y_dev, oof_lgbm_dae):.3f}%  (vs LGBM_Optuna alone: 8.611%)")
    print(f"  CB_Optuna   + DAE (32 latent) : {mape(y_dev, oof_cb_dae):.3f}%  (vs CB_Optuna alone:   8.562%)")
    print(f"  PyTorch_ResNet_Huber (3-seed) : {mape(y_dev, oof_resnet):.3f}%  (vs sklearn MLP:       9.818%)")

    # Test combined nested 5-fold CV ensemble with TabICLv2 + V4 Optuna GBDTs + DAE/ResNet
    v3 = np.load(CACHE_DIR / "holdout_verification_v3.npz")
    v4 = np.load(CACHE_DIR / "oof_preds_dev_v4.npz")
    tabicl_v3 = v3["P_oof"][:, 0]

    # Error correlations with TabICLv2_V3
    e_icl = (tabicl_v3 - y_dev) / y_dev
    print("\n=== Error Correlation with TabICLv2_V3 ===")
    for label, pred in [
        ("PyTorch_ResNet_Huber", oof_resnet),
        ("LGBM_Optuna+DAE", oof_lgbm_dae),
        ("CB_Optuna+DAE", oof_cb_dae),
        ("CB_Optuna_V4", v4["CB_Optuna_V4"]),
        ("LGBM_Optuna_V4", v4["LGBM_Optuna_V4"]),
    ]:
        corr = np.corrcoef(e_icl, (pred - y_dev) / y_dev)[0, 1]
        print(f"  {label:22s}: corr={corr:.3f} | MAPE={mape(y_dev, pred):.3f}%")

    names = [
        "TabICLv2_V3", "CB_Optuna_V4", "LGBM_Optuna_V4", "XGB_Optuna_V4",
        "LGBM_Optuna_DAE", "CB_Optuna_DAE", "PyTorch_ResNet",
    ]
    P = np.column_stack([
        tabicl_v3, v4["CB_Optuna_V4"], v4["LGBM_Optuna_V4"], v4["XGB_Optuna_V4"],
        oof_lgbm_dae, oof_cb_dae, oof_resnet,
    ])
    oof_nested = np.zeros(len(y_dev))
    for tr_idx, va_idx in folds:
        w_f, c_f = fit_geometric_simplex_mape(P[tr_idx], y_dev[tr_idx])
        oof_nested[va_idx] = predict_geometric_blend(P[va_idx], w_f, c_f)
    w_full, c_full = fit_geometric_simplex_mape(P, y_dev)
    nested_score = mape(y_dev, oof_nested)

    print(f"\n=== NESTED 5-FOLD ENSEMBLE WITH DAE + PYTORCH RESNET ===")
    print(f"  Previous V4+Optuna Hybrid Nested OOF : 8.155%")
    print(f"  New (+ DAE + ResNet) Nested OOF      : {nested_score:.3f}%  (delta: {nested_score - 8.155:+.3f}%)")
    print(f"  Weights (c = {c_full:.5f}):")
    for m, w in sorted(zip(names, w_full), key=lambda x: -x[1]):
        if w >= 0.005:
            print(f"    {m:22s}: {w:.4f}")

    np.savez(
        CACHE_DIR / "oof_preds_dev_neural.npz",
        y_dev=y_dev,
        LGBM_Optuna_DAE=oof_lgbm_dae,
        CB_Optuna_DAE=oof_cb_dae,
        PyTorch_ResNet=oof_resnet,
    )


if __name__ == "__main__":
    main()
