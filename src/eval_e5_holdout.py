"""Strict Zero-Leakage Locked Holdout Verification (750 untouched rows) for the 3 E5-enhanced models:
  - SVR_MKL_v3_E5
  - HuberKRR_MKL_v3_E5
  - PyTorch_DualTower_E5

And full ensemble progression comparison against our 7.976% CV / 7.712% Holdout MKL v2 record!
"""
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import haversine_distances
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVR

from data import (
    load_labeled_data,
    make_dev_holdout_split,
    make_cv_folds,
    mape,
    RANDOM_STATE,
)
from features import RichFeatureBuilderV2
from linear_features import LinearKernelFeatureBuilder
from exp_mkl_v2 import (
    extract_v5_text_area_features,
    fit_predict_huber_krr,
    compute_hybrid_ard_weights,
    EARTH_RADIUS_KM,
)
from exp_e5_mkl_v3_and_resnet import (
    load_embeddings_for_df,
    center_and_normalize,
    DualTowerResNet,
    DEVICE,
)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
E5_MODELS = ["SVR_MKL_v3_E5", "HuberKRR_MKL_v3_E5", "PyTorch_DualTower_E5"]


def build_e5_oof_features_3way(E_tr, y_tr_log, knn15_tr, E_va, knn15_va, E_ho, knn15_ho, seed):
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
    k5_ho, s1_ho = knn_block(E_ho, False)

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
        mk_df(m_r.predict(E_ho), m_res.predict(E_ho), knn15_ho, k5_ho, s1_ho),
    )


def fit_predict_dual_tower_3way(Xtr, Etr, ytr_c, Xva, Eva, yva_c, Xho, Eho, seeds=(0, 1, 2), epochs=75):
    Xtr_t, Etr_t, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Etr, dtype=torch.float32), torch.tensor(ytr_c, dtype=torch.float32)
    Xva_t, Eva_t, yva_t = torch.tensor(Xva, dtype=torch.float32), torch.tensor(Eva, dtype=torch.float32), torch.tensor(yva_c, dtype=torch.float32)
    Xho_t, Eho_t = torch.tensor(Xho, dtype=torch.float32), torch.tensor(Eho, dtype=torch.float32)

    va_sum = np.zeros(len(Xva), dtype=np.float64)
    ho_sum = np.zeros(len(Xho), dtype=np.float64)
    for s in seeds:
        np.random.seed(42 + s * 100)
        torch.manual_seed(42 + s * 100)
        model = DualTowerResNet(Xtr.shape[1], Etr.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.SmoothL1Loss(beta=0.12)
        loader = DataLoader(TensorDataset(Xtr_t, Etr_t, ytr_t), batch_size=128, shuffle=True)

        best_val = float("inf")
        best_va, best_ho = None, None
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
                    best_ho = model(Xho_t, Eho_t).numpy().copy()
        va_sum += best_va
        ho_sum += best_ho
    return va_sum / len(seeds), ho_sum / len(seeds)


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


def main():
    t0 = time.time()
    dev_df, holdout_df = make_dev_holdout_split(load_labeled_data())
    folds = make_cv_folds(dev_df, n_splits=5, random_state=RANDOM_STATE)

    y_dev, area_dev = dev_df["price"].values, dev_df["area"].values
    y_ho, area_ho = holdout_df["price"].values, holdout_df["area"].values

    v5_dev = extract_v5_text_area_features(dev_df)
    v5_ho = extract_v5_text_area_features(holdout_df)

    E_dev = load_embeddings_for_df(dev_df)
    E_ho = load_embeddings_for_df(holdout_df)

    corpus_dev = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values
    corpus_ho = (holdout_df["address"].fillna("") + " " + holdout_df["text"].fillna("")).values
    addr_dev = dev_df["address"].fillna("").values
    addr_ho = holdout_df["address"].fillna("").values

    with open(CACHE_DIR / "best_mkl_v3_e5_params.json") as f:
        ep = json.load(f)

    oof = {m: np.zeros(len(dev_df)) for m in E5_MODELS}
    ho_log_sum = {m: np.zeros(len(holdout_df)) for m in E5_MODELS}

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ft = time.time()
        fold_train = dev_df.iloc[tr_idx].reset_index(drop=True)
        fold_val = dev_df.iloc[va_idx].reset_index(drop=True)

        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_va_log = np.log(y_dev[va_idx] / area_dev[va_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean
        y_va_c = y_va_log - y_mean
        area_va = area_dev[va_idx]

        # 1. Fit RichFeatureBuilderV2 strictly on fold_train
        fb_v4 = RichFeatureBuilderV2(random_state=RANDOM_STATE + fold_idx)
        X_tr_num, X_tr_cat = fb_v4.fit_transform_train(fold_train, fold_train["price"])
        X_va_num, X_va_cat = fb_v4.transform(fold_val)
        X_ho_num, X_ho_cat = fb_v4.transform(holdout_df)

        # 2. Fold-centered E5 embeddings + leak-free E5 OOF features
        E_tr, E_va, E_ho_c = center_and_normalize(E_dev[tr_idx], E_dev[va_idx], E_ho)
        e5_tr_df, e5_va_df, e5_ho_df = build_e5_oof_features_3way(
            E_tr, y_tr_log, X_tr_num["knn_wmean_k15"].values,
            E_va, X_va_num["knn_wmean_k15"].values,
            E_ho_c, X_ho_num["knn_wmean_k15"].values,
            seed=RANDOM_STATE + fold_idx,
        )

        X_tr_v5e = pd.concat([X_tr_num.reset_index(drop=True), v5_dev.iloc[tr_idx].reset_index(drop=True), e5_tr_df.reset_index(drop=True)], axis=1)
        X_va_v5e = pd.concat([X_va_num.reset_index(drop=True), v5_dev.iloc[va_idx].reset_index(drop=True), e5_va_df.reset_index(drop=True)], axis=1)
        X_ho_v5e = pd.concat([X_ho_num.reset_index(drop=True), v5_ho.reset_index(drop=True), e5_ho_df.reset_index(drop=True)], axis=1)

        fb_full = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=20,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_full = fb_full.fit_transform(X_tr_v5e, X_tr_cat.reset_index(drop=True), y_tr_log)
        X_va_full = fb_full.transform(X_va_v5e, X_va_cat.reset_index(drop=True))
        X_ho_full = fb_full.transform(X_ho_v5e, X_ho_cat.reset_index(drop=True))

        w_h75 = compute_hybrid_ard_weights(X_tr_full, y_tr_c, lgbm_frac=0.75, power=0.50, floor=0.08, seed=RANDOM_STATE + fold_idx)
        D_l1_tr = cdist(X_tr_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]
        D_l1_va = cdist(X_va_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]
        D_l1_ho = cdist(X_ho_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]

        c_tr = np.radians(X_tr_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_va = np.radians(X_va_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_ho = np.radians(X_ho_num[["gps_lat", "gps_lon"]].values.astype(np.float64))
        D_geo_tr = haversine_distances(c_tr, c_tr) * EARTH_RADIUS_KM
        D_geo_va = haversine_distances(c_va, c_tr) * EARTH_RADIUS_KM
        D_geo_ho = haversine_distances(c_ho, c_tr) * EARTH_RADIUS_KM

        wvec = TfidfVectorizer(max_features=22000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        W_tr, W_va, W_ho = wvec.fit_transform(corpus_dev[tr_idx]), wvec.transform(corpus_dev[va_idx]), wvec.transform(corpus_ho)
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=22000, min_df=5, sublinear_tf=True)
        C_tr, C_va, C_ho = cvec.fit_transform(corpus_dev[tr_idx]), cvec.transform(corpus_dev[va_idx]), cvec.transform(corpus_ho)
        avec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, min_df=2, sublinear_tf=True)
        A_tr, A_va, A_ho = avec.fit_transform(addr_dev[tr_idx]), avec.transform(addr_dev[va_idx]), avec.transform(addr_ho)

        K_txt_tr = 0.6 * (W_tr @ W_tr.T).toarray() + 0.4 * (C_tr @ C_tr.T).toarray()
        K_txt_va = 0.6 * (W_va @ W_tr.T).toarray() + 0.4 * (C_va @ C_tr.T).toarray()
        K_txt_ho = 0.6 * (W_ho @ W_tr.T).toarray() + 0.4 * (C_ho @ C_tr.T).toarray()

        K_addr_tr = (A_tr @ A_tr.T).toarray()
        K_addr_va = (A_va @ A_tr.T).toarray()
        K_addr_ho = (A_ho @ A_tr.T).toarray()

        K_lin_tr = (X_tr_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_va = (X_va_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_ho = (X_ho_full @ X_tr_full.T) / X_tr_full.shape[1]

        K_e5_tr, K_e5_va, K_e5_ho = E_tr @ E_tr.T, E_va @ E_tr.T, E_ho_c @ E_tr.T
        D_e5_tr = np.clip(1.0 - K_e5_tr, 0.0, 2.0)
        D_e5_va = np.clip(1.0 - K_e5_va, 0.0, 2.0)
        D_e5_ho = np.clip(1.0 - K_e5_ho, 0.0, 2.0)

        def make_K(p):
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
            Kho = (
                np.exp(-p["gamma_lap1"] * D_l1_ho) + p["w_lap2"] * np.exp(-p["gamma_lap2"] * D_l1_ho)
                + p["w_geo1"] * np.exp(-p["gamma_geo1"] * D_geo_ho) + p["w_geo2"] * np.exp(-p["gamma_geo2"] * D_geo_ho)
                + p["w_txt"] * K_txt_ho + p["w_addr"] * K_addr_ho + p["w_lin"] * K_lin_ho
                + p["w_e5_cos"] * K_e5_ho + p["w_e5_rbf"] * np.exp(-p["gamma_e5"] * D_e5_ho)
            )
            return Ktr, Kva, Kho

        def record(name, p_va_c, p_ho_c):
            oof[name][va_idx] = np.exp(np.clip(p_va_c + y_mean, 9.5, 13.5)) * area_va
            ho_log_sum[name] += np.clip(p_ho_c + y_mean, 9.5, 13.5)

        # 1. SVR_MKL_v3_E5
        p = ep["SVR_MKL_v3_E5"]
        Ktr, Kva, Kho = make_K(p)
        m = SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"]).fit(Ktr, y_tr_c)
        record("SVR_MKL_v3_E5", m.predict(Kva), m.predict(Kho))

        # 2. HuberKRR_MKL_v3_E5
        p = ep["HuberKRR_MKL_v3_E5"]
        Ktr, Kva, Kho = make_K(p)
        pb = fit_predict_huber_krr(Ktr, y_tr_c, np.vstack([Kva, Kho]), alpha=p["alpha"], delta=p["delta"], n_iter=7)
        record("HuberKRR_MKL_v3_E5", pb[:len(va_idx)], pb[len(va_idx):])

        # 3. PyTorch_DualTower_E5
        qt = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=RANDOM_STATE + fold_idx)
        Xtr_qt = np.clip(qt.fit_transform(X_tr_v5e.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)
        Xva_qt = np.clip(qt.transform(X_va_v5e.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)
        Xho_qt = np.clip(qt.transform(X_ho_v5e.fillna(0.0).replace([np.inf, -np.inf], 0.0).values), -5.0, 5.0).astype(np.float32)
        sc_e = StandardScaler()
        Etr_s = sc_e.fit_transform(E_tr).astype(np.float32)
        Eva_s = sc_e.transform(E_va).astype(np.float32)
        Eho_s = sc_e.transform(E_ho_c).astype(np.float32)
        p_va_dt, p_ho_dt = fit_predict_dual_tower_3way(Xtr_qt, Etr_s, y_tr_c, Xva_qt, Eva_s, y_va_c, Xho_qt, Eho_s, seeds=(0, 1, 2), epochs=75)
        record("PyTorch_DualTower_E5", p_va_dt, p_ho_dt)

        print(
            f"Fold {fold_idx + 1}/5 ({time.time() - ft:.1f}s) | "
            f"SVR_v3_E5: {mape(y_dev[va_idx], oof['SVR_MKL_v3_E5'][va_idx]):.3f}% | "
            f"HuberKRR_v3_E5: {mape(y_dev[va_idx], oof['HuberKRR_MKL_v3_E5'][va_idx]):.3f}% | "
            f"DualTower_E5: {mape(y_dev[va_idx], oof['PyTorch_DualTower_E5'][va_idx]):.3f}%",
            flush=True,
        )

    ho_preds = {m: np.exp(ho_log_sum[m] / 5.0) * area_ho for m in E5_MODELS}
    np.savez(
        CACHE_DIR / "holdout_verification_e5.npz",
        **{f"oof_{m}": oof[m] for m in E5_MODELS},
        **{f"ho_{m}": ho_preds[m] for m in E5_MODELS},
    )

    print("\n================ E5-ENHANCED SINGLE-MODEL RESULTS (5-FOLD CV vs LOCKED HOLDOUT) ================")
    for m in E5_MODELS:
        cv_sc = mape(y_dev, oof[m])
        ho_sc = mape(y_ho, ho_preds[m])
        res_c = minimize(lambda c: mape(y_dev, c[0] * oof[m]), [0.99], method="Nelder-Mead")
        ho_cal = mape(y_ho, float(res_c.x[0]) * ho_preds[m])
        print(f"  {m:24s} | 5-Fold CV: {cv_sc:.3f}% | Holdout: {ho_sc:.3f}% | HO (cal): {ho_cal:.3f}%")

    # Full Ensemble Progression
    prev = dict(np.load(CACHE_DIR / "holdout_verification_4paradigm.npz"))
    prev_models = [
        "TabICLv2_clean_log", "CatBoost_Optuna_V4", "LGBM_Optuna_V4",
        "XGB_Optuna_V4", "LGBM_Optuna_DAE", "CB_Optuna_DAE", "PyTorch_ResNet_Huber",
    ]
    prev_oof = {m: prev["P_oof"][:, i] for i, m in enumerate(prev_models)}
    prev_ho = {m: prev["P_hold"][:, i] for i, m in enumerate(prev_models)}
    mkl2 = dict(np.load(CACHE_DIR / "holdout_verification_mkl_v2.npz"))
    mkl2_names = ["KRR_MKL_v2_ARD", "HuberKRR_MKL_v2_ARD", "SVR_MKL_v2_ARD", "HuberKRR_Clean_MKL_v2"]

    all_oof = {**prev_oof, **{m: mkl2[f"oof_{m}"] for m in mkl2_names}, **oof}
    all_ho = {**prev_ho, **{m: mkl2[f"ho_{m}"] for m in mkl2_names}, **ho_preds}

    def eval_ens(label, names):
        P_d = np.column_stack([all_oof[n] for n in names])
        P_h = np.column_stack([all_ho[n] for n in names])
        nest = np.zeros(len(y_dev))
        for tr_i, va_i in folds:
            w, c = fit_geometric_simplex_mape(P_d[tr_i], y_dev[tr_i])
            nest[va_i] = predict_geometric_blend(P_d[va_i], w, c)
        w, c = fit_geometric_simplex_mape(P_d, y_dev)
        ho = mape(y_ho, predict_geometric_blend(P_h, w, c))
        print(f"{label:52s} | Nested CV: {mape(y_dev, nest):.3f}% | Holdout: {ho:.3f}%")
        return w, c

    print("\n================ ENSEMBLE PROGRESSION (NESTED 5-FOLD CV vs LOCKED HOLDOUT) ================")
    eval_ens("1. Original 4-Paradigm Ensemble", prev_models)
    eval_ens("2. 5-Paradigm Ensemble (MKL v2)", prev_models + mkl2_names)
    names_e5 = ["TabICLv2_clean_log", "LGBM_Optuna_V4", "CatBoost_Optuna_V4", "PyTorch_ResNet_Huber", "PyTorch_DualTower_E5", "SVR_MKL_v3_E5", "HuberKRR_MKL_v3_E5", "KRR_MKL_v2_ARD"]
    w_e5, c_e5 = eval_ens("3. 5-Paradigm + E5 (MKL v3 + DualTower ResNet)", names_e5)

    print(f"\nLearned 5-Paradigm + E5 Weights (c = {c_e5:.5f}):")
    for name, wt in sorted(zip(names_e5, w_e5), key=lambda x: -x[1]):
        if wt >= 0.001:
            print(f"  {name:28s}: {wt * 100:6.2f}%")

    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
