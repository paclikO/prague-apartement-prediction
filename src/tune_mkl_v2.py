"""Optuna Hyperparameter & Multi-Kernel Tuning for MKL v2 strictly on 5-fold CV (dev_df only):
  1. KRR_MKL_v2_ARD        (L2 KRR + Hybrid 75% LGBM-Gain/25% Ridge ARD + V5 Text-Area + Multi-Scale Geo + Address/Text TF-IDF)
  2. HuberKRR_MKL_v2_ARD   (IRLS Huber-loss KRR on MKL v2)
  3. SVR_MKL_v2_ARD        (L1 epsilon-insensitive SVR on MKL v2)
  4. HuberKRR_Clean_MKL_v2 (Zero meta-features Deterministic MKL + Huber-KRR for maximum ensemble diversity)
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
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import haversine_distances
from sklearn.svm import SVR

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE
from linear_features import LinearKernelFeatureBuilder
from exp_mkl_v2 import (
    extract_v5_text_area_features,
    fit_predict_huber_krr,
    compute_hybrid_ard_weights,
    META_PREFIXES,
    EARTH_RADIUS_KM,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v4.pkl"


def eval_oof(folds_data, y_dev, fn):
    oof = np.zeros(len(y_dev))
    for fd in folds_data:
        p_c = fn(fd)
        oof[fd["va_idx"]] = np.exp(np.clip(p_c + fd["y_mean"], 9.5, 13.5)) * fd["area_va"]
    return mape(y_dev, oof), oof


def build_mkl_v2(fd, p, clean: bool = False):
    D_l1_tr = fd["D_l1_cln_tr"] if clean else fd["D_l1_h75_tr"]
    D_l1_va = fd["D_l1_cln_va"] if clean else fd["D_l1_h75_va"]
    Ktr = (
        np.exp(-p["gamma_lap1"] * D_l1_tr)
        + p["w_lap2"] * np.exp(-p["gamma_lap2"] * D_l1_tr)
        + p["w_geo1"] * np.exp(-p["gamma_geo1"] * fd["D_geo_tr"])
        + p["w_geo2"] * np.exp(-p["gamma_geo2"] * fd["D_geo_tr"])
        + p["w_txt"] * fd["K_txt_tr"]
        + p["w_addr"] * fd["K_addr_tr"]
    )
    Kva = (
        np.exp(-p["gamma_lap1"] * D_l1_va)
        + p["w_lap2"] * np.exp(-p["gamma_lap2"] * D_l1_va)
        + p["w_geo1"] * np.exp(-p["gamma_geo1"] * fd["D_geo_va"])
        + p["w_geo2"] * np.exp(-p["gamma_geo2"] * fd["D_geo_va"])
        + p["w_txt"] * fd["K_txt_va"]
        + p["w_addr"] * fd["K_addr_va"]
    )
    if not clean and p.get("w_lin", 0.0) > 0.0:
        Ktr = Ktr + p["w_lin"] * fd["K_lin_tr"]
        Kva = Kva + p["w_lin"] * fd["K_lin_va"]
    return Ktr, Kva


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values
    v5_all = extract_v5_text_area_features(dev_df)
    corpus_all = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values
    addr_all = dev_df["address"].fillna("").values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)

    print("Precomputing compact MKL v2 fold blocks...", flush=True)
    folds_data = []
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean

        X_tr_num_v5 = pd.concat([fc["X_tr_num"].reset_index(drop=True), v5_all.iloc[tr_idx].reset_index(drop=True)], axis=1)
        X_va_num_v5 = pd.concat([fc["X_va_num"].reset_index(drop=True), v5_all.iloc[va_idx].reset_index(drop=True)], axis=1)

        fb_full = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=20,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_full = fb_full.fit_transform(X_tr_num_v5, fc["X_tr_cat"].reset_index(drop=True), y_tr_log)
        X_va_full = fb_full.transform(X_va_num_v5, fc["X_va_cat"].reset_index(drop=True))

        clean_cols = [c for c in X_tr_num_v5.columns if not any(c.startswith(p) for p in META_PREFIXES)]
        fb_clean = LinearKernelFeatureBuilder(
            winsor_pct=0.5, use_ohe=True, ohe_min_freq=15,
            use_splines=False, use_spatial_rbf=False, use_domain_inter=False, poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_clean = fb_clean.fit_transform(X_tr_num_v5[clean_cols], fc["X_tr_cat"].reset_index(drop=True), y_tr_log)
        X_va_clean = fb_clean.transform(X_va_num_v5[clean_cols], fc["X_va_cat"].reset_index(drop=True))

        w_h75 = compute_hybrid_ard_weights(X_tr_full, y_tr_c, lgbm_frac=0.75, power=0.50, floor=0.08, seed=RANDOM_STATE + fold_idx)
        w_cln = compute_hybrid_ard_weights(X_tr_clean, y_tr_c, lgbm_frac=0.65, power=0.45, floor=0.08, seed=RANDOM_STATE + 100 + fold_idx)

        D_l1_h75_tr = cdist(X_tr_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]
        D_l1_h75_va = cdist(X_va_full * w_h75[None, :], X_tr_full * w_h75[None, :], metric="cityblock") / X_tr_full.shape[1]

        D_l1_cln_tr = cdist(X_tr_clean * w_cln[None, :], X_tr_clean * w_cln[None, :], metric="cityblock") / X_tr_clean.shape[1]
        D_l1_cln_va = cdist(X_va_clean * w_cln[None, :], X_tr_clean * w_cln[None, :], metric="cityblock") / X_tr_clean.shape[1]

        c_tr = np.radians(fc["X_tr_num"][["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_va = np.radians(fc["X_va_num"][["gps_lat", "gps_lon"]].values.astype(np.float64))
        D_geo_tr = haversine_distances(c_tr, c_tr) * EARTH_RADIUS_KM
        D_geo_va = haversine_distances(c_va, c_tr) * EARTH_RADIUS_KM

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
        K_lin_tr = (X_tr_full @ X_tr_full.T) / X_tr_full.shape[1]
        K_lin_va = (X_va_full @ X_tr_full.T) / X_tr_full.shape[1]

        folds_data.append(
            dict(
                tr_idx=tr_idx, va_idx=va_idx, y_tr_c=y_tr_c, y_mean=y_mean, area_va=area_dev[va_idx],
                D_l1_h75_tr=D_l1_h75_tr, D_l1_h75_va=D_l1_h75_va,
                D_l1_cln_tr=D_l1_cln_tr, D_l1_cln_va=D_l1_cln_va,
                D_geo_tr=D_geo_tr, D_geo_va=D_geo_va,
                K_txt_tr=K_txt_tr, K_txt_va=K_txt_va,
                K_addr_tr=K_addr_tr, K_addr_va=K_addr_va,
                K_lin_tr=K_lin_tr, K_lin_va=K_lin_va,
            )
        )
    print(f"Precomputation done in {time.time() - t0:.1f}s", flush=True)

    best_params = {}
    oof_dict = {}

    def suggest_mkl_params(trial, clean: bool = False):
        p = dict(
            gamma_lap1=trial.suggest_float("gamma_lap1", 1.2, 4.5, log=True),
            w_lap2=trial.suggest_float("w_lap2", 0.0, 0.8),
            gamma_lap2=trial.suggest_float("gamma_lap2", 0.3, 1.5, log=True),
            w_geo1=trial.suggest_float("w_geo1", 0.05, 0.7),
            gamma_geo1=trial.suggest_float("gamma_geo1", 1.5, 8.0, log=True),
            w_geo2=trial.suggest_float("w_geo2", 0.0, 0.5),
            gamma_geo2=trial.suggest_float("gamma_geo2", 0.2, 1.5, log=True),
            w_txt=trial.suggest_float("w_txt", 0.1, 0.7),
            w_addr=trial.suggest_float("w_addr", 0.0, 0.45),
        )
        if not clean:
            p["w_lin"] = trial.suggest_float("w_lin", 0.0, 0.3)
        return p

    # 1. KRR_MKL_v2_ARD (35 trials — fast!)
    def obj_krr(trial):
        alpha = trial.suggest_float("alpha", 0.05, 1.0, log=True)
        p = suggest_mkl_params(trial, clean=False)
        sc, _ = eval_oof(
            folds_data, y_dev,
            lambda fd: (lambda K: KernelRidge(alpha=alpha, kernel="precomputed").fit(K[0], fd["y_tr_c"]).predict(K[1]))(build_mkl_v2(fd, p, clean=False)),
        )
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=61))
    st.optimize(obj_krr, n_trials=35)
    bp = st.best_params
    sc, oof = eval_oof(
        folds_data, y_dev,
        lambda fd: (lambda K: KernelRidge(alpha=bp["alpha"], kernel="precomputed").fit(K[0], fd["y_tr_c"]).predict(K[1]))(build_mkl_v2(fd, bp, clean=False)),
    )
    best_params["KRR_MKL_v2_ARD"] = bp
    oof_dict["KRR_MKL_v2_ARD"] = oof
    print(f"1. KRR_MKL_v2_ARD        : {sc:.3f}% | alpha={bp['alpha']:.3f}, g1={bp['gamma_lap1']:.2f}, w_txt={bp['w_txt']:.2f}, w_addr={bp['w_addr']:.2f}", flush=True)

    # 2. HuberKRR_MKL_v2_ARD (18 trials — IRLS Huber in RKHS!)
    def obj_huber(trial):
        alpha = trial.suggest_float("alpha", 0.05, 1.0, log=True)
        delta = trial.suggest_float("delta", 0.06, 0.25, log=True)
        p = suggest_mkl_params(trial, clean=False)
        sc, _ = eval_oof(
            folds_data, y_dev,
            lambda fd: (lambda K: fit_predict_huber_krr(K[0], fd["y_tr_c"], K[1], alpha=alpha, delta=delta, n_iter=6))(build_mkl_v2(fd, p, clean=False)),
        )
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=62))
    # Enqueue KRR's best kernel params as warm start!
    warm = dict(best_params["KRR_MKL_v2_ARD"])
    warm["delta"] = 0.12
    st.enqueue_trial(warm)
    st.optimize(obj_huber, n_trials=18)
    bp = st.best_params
    sc, oof = eval_oof(
        folds_data, y_dev,
        lambda fd: (lambda K: fit_predict_huber_krr(K[0], fd["y_tr_c"], K[1], alpha=bp["alpha"], delta=bp["delta"], n_iter=7))(build_mkl_v2(fd, bp, clean=False)),
    )
    best_params["HuberKRR_MKL_v2_ARD"] = bp
    oof_dict["HuberKRR_MKL_v2_ARD"] = oof
    print(f"2. HuberKRR_MKL_v2_ARD   : {sc:.3f}% | alpha={bp['alpha']:.3f}, delta={bp['delta']:.3f}, g1={bp['gamma_lap1']:.2f}", flush=True)

    # 3. SVR_MKL_v2_ARD (22 trials — L1 epsilon-loss in RKHS!)
    def obj_svr(trial):
        C = trial.suggest_float("C", 0.15, 2.5, log=True)
        epsilon = trial.suggest_float("epsilon", 0.001, 0.02, log=True)
        p = suggest_mkl_params(trial, clean=False)
        sc, _ = eval_oof(
            folds_data, y_dev,
            lambda fd: (lambda K: SVR(kernel="precomputed", C=C, epsilon=epsilon).fit(K[0], fd["y_tr_c"]).predict(K[1]))(build_mkl_v2(fd, p, clean=False)),
        )
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=63))
    warm_s = {k: v for k, v in best_params["KRR_MKL_v2_ARD"].items() if k != "alpha"}
    warm_s["C"] = 0.45
    warm_s["epsilon"] = 0.004
    st.enqueue_trial(warm_s)
    st.optimize(obj_svr, n_trials=22)
    bp = st.best_params
    sc, oof = eval_oof(
        folds_data, y_dev,
        lambda fd: (lambda K: SVR(kernel="precomputed", C=bp["C"], epsilon=bp["epsilon"]).fit(K[0], fd["y_tr_c"]).predict(K[1]))(build_mkl_v2(fd, bp, clean=False)),
    )
    best_params["SVR_MKL_v2_ARD"] = bp
    oof_dict["SVR_MKL_v2_ARD"] = oof
    print(f"3. SVR_MKL_v2_ARD        : {sc:.3f}% | C={bp['C']:.3f}, eps={bp['epsilon']:.4f}, g1={bp['gamma_lap1']:.2f}", flush=True)

    # 4. HuberKRR_Clean_MKL_v2 (18 trials — ZERO meta-features deterministic MKL!)
    def obj_clean(trial):
        alpha = trial.suggest_float("alpha", 0.05, 1.0, log=True)
        delta = trial.suggest_float("delta", 0.06, 0.25, log=True)
        p = suggest_mkl_params(trial, clean=True)
        sc, _ = eval_oof(
            folds_data, y_dev,
            lambda fd: (lambda K: fit_predict_huber_krr(K[0], fd["y_tr_c"], K[1], alpha=alpha, delta=delta, n_iter=6))(build_mkl_v2(fd, p, clean=True)),
        )
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=64))
    st.optimize(obj_clean, n_trials=18)
    bp = st.best_params
    sc, oof = eval_oof(
        folds_data, y_dev,
        lambda fd: (lambda K: fit_predict_huber_krr(K[0], fd["y_tr_c"], K[1], alpha=bp["alpha"], delta=bp["delta"], n_iter=7))(build_mkl_v2(fd, bp, clean=True)),
    )
    best_params["HuberKRR_Clean_MKL_v2"] = bp
    oof_dict["HuberKRR_Clean_MKL_v2"] = oof
    print(f"4. HuberKRR_Clean_MKL_v2 : {sc:.3f}% | alpha={bp['alpha']:.3f}, delta={bp['delta']:.3f}, w_geo1={bp['w_geo1']:.2f}, w_txt={bp['w_txt']:.2f}", flush=True)

    with open(CACHE_DIR / "best_mkl_v2_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    np.savez(CACHE_DIR / "oof_preds_dev_mkl_v2.npz", **oof_dict)

    print(f"\n=== Tuned MKL v2 5-Fold OOF Summary ({time.time() - t0:.1f}s) ===")
    for k, v in sorted(oof_dict.items(), key=lambda x: mape(y_dev, x[1])):
        print(f"  {k:26s}: {mape(y_dev, v):.3f}%")


if __name__ == "__main__":
    main()
