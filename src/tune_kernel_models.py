"""Stage 3b: Optuna Hyperparameter & Kernel Engineering Trials strictly on 5-fold CV (dev_df only):
  1. KRR_WeightedRBF        (Feature-weighted RBF Kernel Ridge)
  2. KRR_WeightedPoly2      (Feature-weighted Polynomial degree-2 Kernel Ridge)
  3. KRR_WeightedMatern32   (Feature-weighted Matérn-3/2 Kernel Ridge)
  4. KRR_WeightedLaplacian  (Feature-weighted Laplacian Kernel Ridge)
  5. SVR_WeightedLaplacian  (Feature-weighted Laplacian SVR with L1 epsilon-loss!)
  6. KRR_Composite_MKL      (Multi-Kernel Learning: Weighted Lap + Haversine Geo + TF-IDF Cosine + Linear)
  7. SVR_Composite_MKL      (Multi-Kernel Learning SVR with L1 epsilon-loss!)
"""
import json
import pickle
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import optuna
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import haversine_distances
from sklearn.svm import SVR

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE
from linear_features import (
    LinearKernelFeatureBuilder,
    compute_feature_weights,
    weighted_laplacian_kernel,
    weighted_rbf_kernel,
    weighted_matern32_kernel,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v4.pkl"
EARTH_RADIUS_KM = 6371.0


def eval_oof(fold_data, y_dev, fit_predict_fn):
    oof = np.zeros(len(y_dev))
    for fold_idx, fd in enumerate(fold_data):
        pred_c = fit_predict_fn(fold_idx, fd)
        pred_log = np.clip(pred_c + fd["y_mean"], 9.5, 13.5)
        oof[fd["va_idx"]] = np.exp(pred_log) * fd["area_va"]
    return mape(y_dev, oof), oof


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values
    corpus_all = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)

    print("Precomputing clean tabular, geographic Haversine, and TF-IDF Cosine kernel blocks...", flush=True)
    fold_data = []
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean

        # Clean compact V4 base (proven best for kernel distance geometry)
        fb_base = LinearKernelFeatureBuilder(
            winsor_pct=0.5,
            use_ohe=False,
            use_splines=False,
            use_spatial_rbf=False,
            use_domain_inter=False,
            poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_base = fb_base.fit_transform(fc["X_tr_num"], fc["X_tr_cat"], y_tr_log)
        X_va_base = fb_base.transform(fc["X_va_num"], fc["X_va_cat"])

        # Also clean V4 + OHE (compact categoricals)
        fb_ohe = LinearKernelFeatureBuilder(
            winsor_pct=0.5,
            use_ohe=True,
            ohe_min_freq=20,
            use_splines=False,
            use_spatial_rbf=False,
            use_domain_inter=False,
            poly_top_k=0,
            random_state=RANDOM_STATE + fold_idx,
        )
        X_tr_ohe = fb_ohe.fit_transform(fc["X_tr_num"], fc["X_tr_cat"], y_tr_log)
        X_va_ohe = fb_ohe.transform(fc["X_va_num"], fc["X_va_cat"])

        # Precompute exact Haversine distance matrices (km)
        c_tr = np.radians(fc["X_tr_num"][["gps_lat", "gps_lon"]].values.astype(np.float64))
        c_va = np.radians(fc["X_va_num"][["gps_lat", "gps_lon"]].values.astype(np.float64))
        D_geo_tr = haversine_distances(c_tr, c_tr) * EARTH_RADIUS_KM
        D_geo_va = haversine_distances(c_va, c_tr) * EARTH_RADIUS_KM

        # Precompute Word+Char TF-IDF Cosine kernel matrices (L2-normalized -> dot product = cosine!)
        wvec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        W_tr = wvec.fit_transform(corpus_all[tr_idx])
        W_va = wvec.transform(corpus_all[va_idx])
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=20000, min_df=5, sublinear_tf=True)
        C_tr = cvec.fit_transform(corpus_all[tr_idx])
        C_va = cvec.transform(corpus_all[va_idx])
        K_txt_tr = 0.6 * (W_tr @ W_tr.T).toarray() + 0.4 * (C_tr @ C_tr.T).toarray()
        K_txt_va = 0.6 * (W_va @ W_tr.T).toarray() + 0.4 * (C_va @ C_tr.T).toarray()

        # Precompute linear kernel (normalized by feature dim)
        K_lin_tr = (X_tr_base @ X_tr_base.T) / X_tr_base.shape[1]
        K_lin_va = (X_va_base @ X_tr_base.T) / X_tr_base.shape[1]

        fold_data.append(
            dict(
                tr_idx=tr_idx,
                va_idx=va_idx,
                y_tr_c=y_tr_c,
                y_mean=y_mean,
                area_va=area_dev[va_idx],
                X_tr_base=X_tr_base,
                X_va_base=X_va_base,
                X_tr_ohe=X_tr_ohe,
                X_va_ohe=X_va_ohe,
                D_geo_tr=D_geo_tr,
                D_geo_va=D_geo_va,
                K_txt_tr=K_txt_tr,
                K_txt_va=K_txt_va,
                K_lin_tr=K_lin_tr,
                K_lin_va=K_lin_va,
            )
        )
    print(f"Precomputation done in {time.time() - t0:.1f}s (base={fold_data[0]['X_tr_base'].shape[1]}, ohe={fold_data[0]['X_tr_ohe'].shape[1]})", flush=True)

    best_params = {}
    oof_dict = {}

    # ------------------------------------------------------------------
    # 1. Weighted RBF Kernel Ridge (15 trials)
    # ------------------------------------------------------------------
    def obj_krr_rbf(trial):
        alpha = trial.suggest_float("alpha", 0.02, 5.0, log=True)
        gamma_mult = trial.suggest_float("gamma_mult", 0.15, 3.0, log=True)
        power = trial.suggest_float("power", 0.2, 1.3)
        floor = trial.suggest_float("floor", 0.01, 0.25, log=True)
        method = trial.suggest_categorical("method", ["ridge_corr", "ridge", "lasso_ridge"])

        def fp(fi, fd):
            X_tr, X_va = fd["X_tr_base"], fd["X_va_base"]
            w = compute_feature_weights(X_tr, fd["y_tr_c"], method=method, power=power, floor=floor, alpha=150.0)
            gamma = gamma_mult / X_tr.shape[1]
            K_tr = weighted_rbf_kernel(X_tr, X_tr, w, gamma)
            K_va = weighted_rbf_kernel(X_va, X_tr, w, gamma)
            return KernelRidge(alpha=alpha, kernel="precomputed").fit(K_tr, fd["y_tr_c"]).predict(K_va)

        sc, _ = eval_oof(fold_data, y_dev, fp)
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=51))
    st.optimize(obj_krr_rbf, n_trials=15)
    bp = st.best_params

    def fp_rbf(fi, fd):
        X_tr, X_va = fd["X_tr_base"], fd["X_va_base"]
        w = compute_feature_weights(X_tr, fd["y_tr_c"], method=bp["method"], power=bp["power"], floor=bp["floor"], alpha=150.0)
        gamma = bp["gamma_mult"] / X_tr.shape[1]
        return KernelRidge(alpha=bp["alpha"], kernel="precomputed").fit(
            weighted_rbf_kernel(X_tr, X_tr, w, gamma), fd["y_tr_c"]
        ).predict(weighted_rbf_kernel(X_va, X_tr, w, gamma))

    sc, oof = eval_oof(fold_data, y_dev, fp_rbf)
    best_params["KRR_WeightedRBF"] = bp
    oof_dict["KRR_WeightedRBF"] = oof
    print(f"1. KRR_WeightedRBF        : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 2. Weighted Polynomial (degree 2) Kernel Ridge (15 trials)
    # ------------------------------------------------------------------
    def obj_krr_poly2(trial):
        alpha = trial.suggest_float("alpha", 0.5, 200.0, log=True)
        gamma_mult = trial.suggest_float("gamma_mult", 0.2, 4.0, log=True)
        coef0 = trial.suggest_float("coef0", 0.5, 5.0)
        power = trial.suggest_float("power", 0.1, 1.2)
        floor = trial.suggest_float("floor", 0.02, 0.3, log=True)

        def fp(fi, fd):
            X_tr, X_va = fd["X_tr_base"], fd["X_va_base"]
            w = compute_feature_weights(X_tr, fd["y_tr_c"], method="ridge_corr", power=power, floor=floor, alpha=150.0)
            sqw = np.sqrt(w)[None, :]
            X1 = X_tr * sqw
            X2 = X_va * sqw
            g = gamma_mult / X_tr.shape[1]
            K_tr = (g * (X1 @ X1.T) + coef0) ** 2
            K_va = (g * (X2 @ X1.T) + coef0) ** 2
            return KernelRidge(alpha=alpha, kernel="precomputed").fit(K_tr, fd["y_tr_c"]).predict(K_va)

        sc, _ = eval_oof(fold_data, y_dev, fp)
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=52))
    st.optimize(obj_krr_poly2, n_trials=15)
    bp = st.best_params

    def fp_poly2(fi, fd):
        X_tr, X_va = fd["X_tr_base"], fd["X_va_base"]
        w = compute_feature_weights(X_tr, fd["y_tr_c"], method="ridge_corr", power=bp["power"], floor=bp["floor"], alpha=150.0)
        sqw = np.sqrt(w)[None, :]
        X1, X2 = X_tr * sqw, X_va * sqw
        g = bp["gamma_mult"] / X_tr.shape[1]
        return KernelRidge(alpha=bp["alpha"], kernel="precomputed").fit(
            (g * (X1 @ X1.T) + bp["coef0"]) ** 2, fd["y_tr_c"]
        ).predict((g * (X2 @ X1.T) + bp["coef0"]) ** 2)

    sc, oof = eval_oof(fold_data, y_dev, fp_poly2)
    best_params["KRR_WeightedPoly2"] = bp
    oof_dict["KRR_WeightedPoly2"] = oof
    print(f"2. KRR_WeightedPoly2      : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 3. Weighted Matérn-3/2 Kernel Ridge (15 trials)
    # ------------------------------------------------------------------
    def obj_krr_matern(trial):
        alpha = trial.suggest_float("alpha", 0.02, 3.0, log=True)
        ls_mult = trial.suggest_float("ls_mult", 0.4, 3.5, log=True)
        power = trial.suggest_float("power", 0.2, 1.3)
        floor = trial.suggest_float("floor", 0.01, 0.25, log=True)

        def fp(fi, fd):
            X_tr, X_va = fd["X_tr_base"], fd["X_va_base"]
            w = compute_feature_weights(X_tr, fd["y_tr_c"], method="ridge_corr", power=power, floor=floor, alpha=150.0)
            ls = ls_mult * np.sqrt(X_tr.shape[1])
            K_tr = weighted_matern32_kernel(X_tr, X_tr, w, ls)
            K_va = weighted_matern32_kernel(X_va, X_tr, w, ls)
            return KernelRidge(alpha=alpha, kernel="precomputed").fit(K_tr, fd["y_tr_c"]).predict(K_va)

        sc, _ = eval_oof(fold_data, y_dev, fp)
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=53))
    st.optimize(obj_krr_matern, n_trials=15)
    bp = st.best_params

    def fp_matern(fi, fd):
        X_tr, X_va = fd["X_tr_base"], fd["X_va_base"]
        w = compute_feature_weights(X_tr, fd["y_tr_c"], method="ridge_corr", power=bp["power"], floor=bp["floor"], alpha=150.0)
        ls = bp["ls_mult"] * np.sqrt(X_tr.shape[1])
        return KernelRidge(alpha=bp["alpha"], kernel="precomputed").fit(
            weighted_matern32_kernel(X_tr, X_tr, w, ls), fd["y_tr_c"]
        ).predict(weighted_matern32_kernel(X_va, X_tr, w, ls))

    sc, oof = eval_oof(fold_data, y_dev, fp_matern)
    best_params["KRR_WeightedMatern32"] = bp
    oof_dict["KRR_WeightedMatern32"] = oof
    print(f"3. KRR_WeightedMatern32   : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 4. Weighted Laplacian Kernel Ridge (25 trials)
    # ------------------------------------------------------------------
    def obj_krr_wlap(trial):
        alpha = trial.suggest_float("alpha", 0.03, 1.5, log=True)
        gamma_mult = trial.suggest_float("gamma_mult", 0.25, 2.5, log=True)
        power = trial.suggest_float("power", 0.15, 1.4)
        floor = trial.suggest_float("floor", 0.005, 0.25, log=True)
        method = trial.suggest_categorical("method", ["ridge_corr", "ridge", "lasso_ridge", "corr"])
        use_ohe = trial.suggest_categorical("use_ohe", [False, True])

        def fp(fi, fd):
            X_tr = fd["X_tr_ohe"] if use_ohe else fd["X_tr_base"]
            X_va = fd["X_va_ohe"] if use_ohe else fd["X_va_base"]
            w = compute_feature_weights(X_tr, fd["y_tr_c"], method=method, power=power, floor=floor, alpha=150.0)
            gamma = gamma_mult / X_tr.shape[1]
            K_tr = weighted_laplacian_kernel(X_tr, X_tr, w, gamma)
            K_va = weighted_laplacian_kernel(X_va, X_tr, w, gamma)
            return KernelRidge(alpha=alpha, kernel="precomputed").fit(K_tr, fd["y_tr_c"]).predict(K_va)

        sc, _ = eval_oof(fold_data, y_dev, fp)
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=54))
    st.optimize(obj_krr_wlap, n_trials=25)
    bp = st.best_params

    def fp_krr_wlap(fi, fd):
        X_tr = fd["X_tr_ohe"] if bp["use_ohe"] else fd["X_tr_base"]
        X_va = fd["X_va_ohe"] if bp["use_ohe"] else fd["X_va_base"]
        w = compute_feature_weights(X_tr, fd["y_tr_c"], method=bp["method"], power=bp["power"], floor=bp["floor"], alpha=150.0)
        gamma = bp["gamma_mult"] / X_tr.shape[1]
        return KernelRidge(alpha=bp["alpha"], kernel="precomputed").fit(
            weighted_laplacian_kernel(X_tr, X_tr, w, gamma), fd["y_tr_c"]
        ).predict(weighted_laplacian_kernel(X_va, X_tr, w, gamma))

    sc, oof = eval_oof(fold_data, y_dev, fp_krr_wlap)
    best_params["KRR_WeightedLaplacian"] = bp
    oof_dict["KRR_WeightedLaplacian"] = oof
    print(f"4. KRR_WeightedLaplacian  : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 5. Weighted Laplacian SVR (L1 epsilon-loss in RKHS!, 25 trials)
    # ------------------------------------------------------------------
    def obj_svr_wlap(trial):
        C = trial.suggest_float("C", 0.15, 3.0, log=True)
        epsilon = trial.suggest_float("epsilon", 0.001, 0.03, log=True)
        gamma_mult = trial.suggest_float("gamma_mult", 0.25, 2.5, log=True)
        power = trial.suggest_float("power", 0.15, 1.4)
        floor = trial.suggest_float("floor", 0.005, 0.25, log=True)
        method = trial.suggest_categorical("method", ["ridge_corr", "ridge", "lasso_ridge"])

        def fp(fi, fd):
            X_tr, X_va = fd["X_tr_base"], fd["X_va_base"]
            w = compute_feature_weights(X_tr, fd["y_tr_c"], method=method, power=power, floor=floor, alpha=150.0)
            gamma = gamma_mult / X_tr.shape[1]
            K_tr = weighted_laplacian_kernel(X_tr, X_tr, w, gamma)
            K_va = weighted_laplacian_kernel(X_va, X_tr, w, gamma)
            return SVR(kernel="precomputed", C=C, epsilon=epsilon).fit(K_tr, fd["y_tr_c"]).predict(K_va)

        sc, _ = eval_oof(fold_data, y_dev, fp)
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=55))
    st.optimize(obj_svr_wlap, n_trials=25)
    bp = st.best_params

    def fp_svr_wlap(fi, fd):
        X_tr, X_va = fd["X_tr_base"], fd["X_va_base"]
        w = compute_feature_weights(X_tr, fd["y_tr_c"], method=bp["method"], power=bp["power"], floor=bp["floor"], alpha=150.0)
        gamma = bp["gamma_mult"] / X_tr.shape[1]
        return SVR(kernel="precomputed", C=bp["C"], epsilon=bp["epsilon"]).fit(
            weighted_laplacian_kernel(X_tr, X_tr, w, gamma), fd["y_tr_c"]
        ).predict(weighted_laplacian_kernel(X_va, X_tr, w, gamma))

    sc, oof = eval_oof(fold_data, y_dev, fp_svr_wlap)
    best_params["SVR_WeightedLaplacian"] = bp
    oof_dict["SVR_WeightedLaplacian"] = oof
    print(f"5. SVR_WeightedLaplacian  : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 6. Composite Multi-Kernel Ridge (WLap + Geo Haversine + TF-IDF Cosine + Linear)
    # ------------------------------------------------------------------
    # Reuse best WLap weighting params as anchor, tune kernel mix + bandwidths!
    bp_lap = best_params["KRR_WeightedLaplacian"]
    # Precompute base WLap distance matrices with best weights for ultra-fast MKL trials
    for fd in fold_data:
        X_tr = fd["X_tr_ohe"] if bp_lap["use_ohe"] else fd["X_tr_base"]
        X_va = fd["X_va_ohe"] if bp_lap["use_ohe"] else fd["X_va_base"]
        w = compute_feature_weights(
            X_tr, fd["y_tr_c"],
            method=bp_lap["method"], power=bp_lap["power"], floor=bp_lap["floor"], alpha=150.0,
        )
        fd["D_wlap_tr"] = cdist(X_tr * w[None, :], X_tr * w[None, :], metric="cityblock") / X_tr.shape[1]
        fd["D_wlap_va"] = cdist(X_va * w[None, :], X_tr * w[None, :], metric="cityblock") / X_tr.shape[1]

    def build_mkl(fd, p):
        K_tr = (
            np.exp(-p["gamma_lap"] * fd["D_wlap_tr"])
            + p["w_geo"] * np.exp(-p["gamma_geo"] * fd["D_geo_tr"])
            + p["w_txt"] * fd["K_txt_tr"]
            + p["w_lin"] * fd["K_lin_tr"]
        )
        K_va = (
            np.exp(-p["gamma_lap"] * fd["D_wlap_va"])
            + p["w_geo"] * np.exp(-p["gamma_geo"] * fd["D_geo_va"])
            + p["w_txt"] * fd["K_txt_va"]
            + p["w_lin"] * fd["K_lin_va"]
        )
        return K_tr, K_va

    def obj_krr_mkl(trial):
        p = dict(
            alpha=trial.suggest_float("alpha", 0.03, 1.5, log=True),
            gamma_lap=trial.suggest_float("gamma_lap", 0.3, 2.5, log=True),
            w_geo=trial.suggest_float("w_geo", 0.0, 0.5),
            gamma_geo=trial.suggest_float("gamma_geo", 0.2, 5.0, log=True),
            w_txt=trial.suggest_float("w_txt", 0.0, 0.6),
            w_lin=trial.suggest_float("w_lin", 0.0, 0.4),
        )

        def fp(fi, fd):
            K_tr, K_va = build_mkl(fd, p)
            return KernelRidge(alpha=p["alpha"], kernel="precomputed").fit(K_tr, fd["y_tr_c"]).predict(K_va)

        sc, _ = eval_oof(fold_data, y_dev, fp)
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=56))
    st.optimize(obj_krr_mkl, n_trials=30)
    bp = st.best_params

    def fp_krr_mkl(fi, fd):
        K_tr, K_va = build_mkl(fd, bp)
        return KernelRidge(alpha=bp["alpha"], kernel="precomputed").fit(K_tr, fd["y_tr_c"]).predict(K_va)

    sc, oof = eval_oof(fold_data, y_dev, fp_krr_mkl)
    best_params["KRR_Composite_MKL"] = bp
    oof_dict["KRR_Composite_MKL"] = oof
    print(f"6. KRR_Composite_MKL      : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 7. Composite Multi-Kernel SVR (L1 epsilon-loss + MKL!)
    # ------------------------------------------------------------------
    def obj_svr_mkl(trial):
        p = dict(
            C=trial.suggest_float("C", 0.15, 3.0, log=True),
            epsilon=trial.suggest_float("epsilon", 0.001, 0.025, log=True),
            gamma_lap=trial.suggest_float("gamma_lap", 0.3, 2.5, log=True),
            w_geo=trial.suggest_float("w_geo", 0.0, 0.5),
            gamma_geo=trial.suggest_float("gamma_geo", 0.2, 5.0, log=True),
            w_txt=trial.suggest_float("w_txt", 0.0, 0.6),
            w_lin=trial.suggest_float("w_lin", 0.0, 0.4),
        )

        def fp(fi, fd):
            K_tr, K_va = build_mkl(fd, p)
            return SVR(kernel="precomputed", C=p["C"], epsilon=p["epsilon"]).fit(K_tr, fd["y_tr_c"]).predict(K_va)

        sc, _ = eval_oof(fold_data, y_dev, fp)
        return sc

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=57))
    st.optimize(obj_svr_mkl, n_trials=30)
    bp = st.best_params

    def fp_svr_mkl(fi, fd):
        K_tr, K_va = build_mkl(fd, bp)
        return SVR(kernel="precomputed", C=bp["C"], epsilon=bp["epsilon"]).fit(K_tr, fd["y_tr_c"]).predict(K_va)

    sc, oof = eval_oof(fold_data, y_dev, fp_svr_mkl)
    best_params["SVR_Composite_MKL"] = bp
    oof_dict["SVR_Composite_MKL"] = oof
    print(f"7. SVR_Composite_MKL      : {sc:.3f}% | {bp}", flush=True)

    # Save results
    with open(CACHE_DIR / "best_kernel_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    np.savez(CACHE_DIR / "oof_preds_dev_kernel.npz", **oof_dict)

    print(f"\n=== Tuned Kernel Models 5-Fold OOF Summary ({time.time() - t0:.1f}s) ===")
    for k, v in sorted(oof_dict.items(), key=lambda x: mape(y_dev, x[1])):
        print(f"  {k:26s}: {mape(y_dev, v):.3f}%")


if __name__ == "__main__":
    main()
