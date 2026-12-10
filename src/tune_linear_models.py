"""Stage 3a: Optuna Hyperparameter & Feature Tuning for Explicit Linear Regression Families
strictly on 5-fold CV (dev_df only):
  1. OLS_Engineered_Pruned  (LinearRegression on collinearity-pruned engineered features)
  2. OLS_PostLasso          (Belloni-Chernozhukov Post-Lasso OLS: L1 screens active set, pure OLS fits!)
  3. Ridge_Engineered_Inter (L2 on full engineered + splines + spatial RBF + OHE + pairwise interactions)
  4. Ridge_Full_Text_Inter  (L2 on engineered tabular + sparse Word+Char TF-IDF)
  5. Lasso_Engineered_Inter (L1 on full engineered + pairwise interactions)
  6. ElasticNet_Eng_Inter   (L1+L2 on full engineered + pairwise interactions)
  7. Huber_Eng_Inter        (L2-regularized Huber loss on engineered features, aligned with MAPE)
"""
import json
import pickle
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import optuna
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    HuberRegressor,
)

from data import load_labeled_data, make_dev_holdout_split, mape, RANDOM_STATE
from linear_features import (
    LinearKernelFeatureBuilder,
    select_collinearity_pruned_cols,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
FOLD_CACHE_PATH = CACHE_DIR / "dev_folds_v4.pkl"


def build_fold_matrices(cached_folds, y_dev, area_dev, cfg: dict):
    """Precompute leak-free fold matrices once for fast Optuna trials."""
    mats = []
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        y_tr_log = np.log(y_dev[tr_idx] / area_dev[tr_idx])
        y_mean = float(np.mean(y_tr_log))
        y_tr_c = y_tr_log - y_mean
        fb = LinearKernelFeatureBuilder(random_state=RANDOM_STATE + fold_idx, **cfg)
        X_tr = fb.fit_transform(fc["X_tr_num"], fc["X_tr_cat"], y_tr_log)
        X_va = fb.transform(fc["X_va_num"], fc["X_va_cat"])
        mats.append((tr_idx, va_idx, X_tr, X_va, y_tr_c, y_mean, area_dev[va_idx]))
    return mats


def eval_oof(mats, y_dev, fit_predict_fn):
    oof = np.zeros(len(y_dev))
    for fold_idx, (tr_idx, va_idx, X_tr, X_va, y_tr_c, y_mean, area_va) in enumerate(mats):
        pred_c = fit_predict_fn(fold_idx, X_tr, X_va, y_tr_c)
        pred_log = np.clip(pred_c + y_mean, 9.5, 13.5)
        oof[va_idx] = np.exp(pred_log) * area_va
    return mape(y_dev, oof), oof


def main():
    t0 = time.time()
    dev_df, _ = make_dev_holdout_split(load_labeled_data())
    y_dev = dev_df["price"].values
    area_dev = dev_df["area"].values
    corpus_all = (dev_df["address"].fillna("") + " " + dev_df["text"].fillna("")).values

    with open(FOLD_CACHE_PATH, "rb") as f:
        cached_folds = pickle.load(f)

    # Prebuild two engineered feature views:
    # View 1: Rich Engineered + Top-35 Pairwise Interactions (for L1, L2, ElasticNet, Post-Lasso OLS, Huber)
    cfg_rich = dict(
        winsor_pct=0.5,
        use_ohe=True,
        ohe_min_freq=15,
        use_splines=True,
        spline_knots=6,
        spline_degree=2,
        use_spatial_rbf=True,
        n_spatial_knots=30,
        use_domain_inter=True,
        poly_top_k=35,
    )
    print("Building Rich Engineered + Top-35 Pairwise Interactions fold matrices...", flush=True)
    mats_rich = build_fold_matrices(cached_folds, y_dev, area_dev, cfg_rich)
    print(f"  mats_rich shape: {mats_rich[0][2].shape} ({time.time() - t0:.1f}s)", flush=True)

    # View 2: Medium Engineered without Poly (for pruned OLS comparison)
    cfg_med = dict(
        winsor_pct=0.5,
        use_ohe=True,
        ohe_min_freq=20,
        use_splines=True,
        spline_knots=5,
        spline_degree=2,
        use_spatial_rbf=True,
        n_spatial_knots=25,
        use_domain_inter=True,
        poly_top_k=0,
    )
    mats_med = build_fold_matrices(cached_folds, y_dev, area_dev, cfg_med)
    print(f"  mats_med shape:  {mats_med[0][2].shape}", flush=True)

    # Prebuild fold-internal TF-IDF matrices for Ridge_Full_Text_Inter
    tfidf_folds = []
    for fold_idx, fc in enumerate(cached_folds):
        tr_idx, va_idx = fc["tr_idx"], fc["va_idx"]
        wvec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        X_tr_w = wvec.fit_transform(corpus_all[tr_idx])
        X_va_w = wvec.transform(corpus_all[va_idx])
        cvec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=20000, min_df=5, sublinear_tf=True)
        X_tr_c = cvec.fit_transform(corpus_all[tr_idx])
        X_va_c = cvec.transform(corpus_all[va_idx])
        tfidf_folds.append((hstack([X_tr_w, X_tr_c]).tocsr(), hstack([X_va_w, X_va_c]).tocsr()))

    best_params = {}
    oof_dict = {}

    # ------------------------------------------------------------------
    # 1. Standard OLS (Collinearity-Pruned Engineered)
    # ------------------------------------------------------------------
    def obj_ols_pruned(trial):
        view = trial.suggest_categorical("view", ["med", "rich"])
        top_k = trial.suggest_int("top_k", 35, 160)
        max_corr = trial.suggest_float("max_corr", 0.75, 0.97)
        mats = mats_med if view == "med" else mats_rich

        def fp(fi, X_tr, X_va, y_tr_c):
            sel = select_collinearity_pruned_cols(X_tr, y_tr_c, max_corr=max_corr, top_k=top_k)
            mdl = LinearRegression().fit(X_tr[:, sel], y_tr_c)
            return mdl.predict(X_va[:, sel])

        score, _ = eval_oof(mats, y_dev, fp)
        return score

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st.optimize(obj_ols_pruned, n_trials=25)
    bp = st.best_params
    mats = mats_med if bp["view"] == "med" else mats_rich
    sc, oof = eval_oof(
        mats, y_dev,
        lambda fi, X_tr, X_va, y_tr_c: (
            lambda sel: LinearRegression().fit(X_tr[:, sel], y_tr_c).predict(X_va[:, sel])
        )(select_collinearity_pruned_cols(X_tr, y_tr_c, max_corr=bp["max_corr"], top_k=bp["top_k"])),
    )
    best_params["OLS_Engineered_Pruned"] = bp
    oof_dict["OLS_Engineered_Pruned"] = oof
    print(f"1. OLS_Engineered_Pruned  : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 2. Post-Lasso OLS (L1 screens active set, pure unpenalized OLS fits!)
    # ------------------------------------------------------------------
    def obj_ols_postlasso(trial):
        alpha = trial.suggest_float("lasso_alpha", 8e-4, 8e-3, log=True)
        max_corr = trial.suggest_float("max_corr", 0.85, 0.99)

        def fp(fi, X_tr, X_va, y_tr_c):
            las = Lasso(alpha=alpha, max_iter=4000).fit(X_tr, y_tr_c)
            active = np.where(np.abs(las.coef_) > 1e-6)[0]
            if len(active) < 5:
                active = np.argsort(np.abs(las.coef_))[-20:]
            # Optional collinearity guard among active set
            order = active[np.argsort(np.abs(las.coef_[active]))[::-1]]
            sel = []
            for idx in order:
                if not sel:
                    sel.append(int(idx))
                    continue
                c_vec = np.abs(X_tr[:, sel].T @ X_tr[:, idx]) / len(X_tr)
                if np.max(c_vec) < max_corr:
                    sel.append(int(idx))
            mdl = LinearRegression().fit(X_tr[:, sel], y_tr_c)
            return mdl.predict(X_va[:, sel])

        score, _ = eval_oof(mats_rich, y_dev, fp)
        return score

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=43))
    st.optimize(obj_ols_postlasso, n_trials=20)
    bp = st.best_params

    def fp_postlasso(fi, X_tr, X_va, y_tr_c):
        las = Lasso(alpha=bp["lasso_alpha"], max_iter=4000).fit(X_tr, y_tr_c)
        active = np.where(np.abs(las.coef_) > 1e-6)[0]
        order = active[np.argsort(np.abs(las.coef_[active]))[::-1]]
        sel = []
        for idx in order:
            if not sel:
                sel.append(int(idx))
                continue
            c_vec = np.abs(X_tr[:, sel].T @ X_tr[:, idx]) / len(X_tr)
            if np.max(c_vec) < bp["max_corr"]:
                sel.append(int(idx))
        return LinearRegression().fit(X_tr[:, sel], y_tr_c).predict(X_va[:, sel])

    sc, oof = eval_oof(mats_rich, y_dev, fp_postlasso)
    best_params["OLS_PostLasso"] = bp
    oof_dict["OLS_PostLasso"] = oof
    print(f"2. OLS_PostLasso          : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 3. L2 Regularized (Ridge on Rich Engineered + Interactions)
    # ------------------------------------------------------------------
    def obj_ridge(trial):
        alpha = trial.suggest_float("alpha", 50.0, 15000.0, log=True)
        score, _ = eval_oof(mats_rich, y_dev, lambda fi, X_tr, X_va, y_tr_c: Ridge(alpha=alpha).fit(X_tr, y_tr_c).predict(X_va))
        return score

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=44))
    st.optimize(obj_ridge, n_trials=25)
    bp = st.best_params
    sc, oof = eval_oof(mats_rich, y_dev, lambda fi, X_tr, X_va, y_tr_c: Ridge(alpha=bp["alpha"]).fit(X_tr, y_tr_c).predict(X_va))
    best_params["Ridge_Engineered_Inter"] = bp
    oof_dict["Ridge_Engineered_Inter"] = oof
    print(f"3. Ridge_Engineered_Inter : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 4. L2 Regularized (Ridge on Engineered + Sparse Word+Char TF-IDF)
    # ------------------------------------------------------------------
    def obj_ridge_txt(trial):
        alpha = trial.suggest_float("alpha", 5.0, 200.0, log=True)
        tab_scale = trial.suggest_float("tab_scale", 0.03, 0.35, log=True)

        def fp(fi, X_tr, X_va, y_tr_c):
            X_tr_t, X_va_t = tfidf_folds[fi]
            X_tr_c = hstack([csr_matrix(X_tr * tab_scale), X_tr_t]).tocsr()
            X_va_c = hstack([csr_matrix(X_va * tab_scale), X_va_t]).tocsr()
            return Ridge(alpha=alpha).fit(X_tr_c, y_tr_c).predict(X_va_c)

        score, _ = eval_oof(mats_rich, y_dev, fp)
        return score

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=45))
    st.optimize(obj_ridge_txt, n_trials=20)
    bp = st.best_params

    def fp_ridge_txt(fi, X_tr, X_va, y_tr_c):
        X_tr_t, X_va_t = tfidf_folds[fi]
        X_tr_c = hstack([csr_matrix(X_tr * bp["tab_scale"]), X_tr_t]).tocsr()
        X_va_c = hstack([csr_matrix(X_va * bp["tab_scale"]), X_va_t]).tocsr()
        return Ridge(alpha=bp["alpha"]).fit(X_tr_c, y_tr_c).predict(X_va_c)

    sc, oof = eval_oof(mats_rich, y_dev, fp_ridge_txt)
    best_params["Ridge_Full_Text_Inter"] = bp
    oof_dict["Ridge_Full_Text_Inter"] = oof
    print(f"4. Ridge_Full_Text_Inter  : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 5. L1 Regularized (Lasso on Rich Engineered + Interactions)
    # ------------------------------------------------------------------
    def obj_lasso(trial):
        alpha = trial.suggest_float("alpha", 4e-4, 8e-3, log=True)
        score, _ = eval_oof(mats_rich, y_dev, lambda fi, X_tr, X_va, y_tr_c: Lasso(alpha=alpha, max_iter=5000).fit(X_tr, y_tr_c).predict(X_va))
        return score

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=46))
    st.optimize(obj_lasso, n_trials=20)
    bp = st.best_params
    sc, oof = eval_oof(mats_rich, y_dev, lambda fi, X_tr, X_va, y_tr_c: Lasso(alpha=bp["alpha"], max_iter=5000).fit(X_tr, y_tr_c).predict(X_va))
    best_params["Lasso_Engineered_Inter"] = bp
    oof_dict["Lasso_Engineered_Inter"] = oof
    print(f"5. Lasso_Engineered_Inter : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 6. L1+L2 Regularized (ElasticNet on Rich Engineered + Interactions)
    # ------------------------------------------------------------------
    def obj_enet(trial):
        alpha = trial.suggest_float("alpha", 5e-4, 1.5e-2, log=True)
        l1_ratio = trial.suggest_float("l1_ratio", 0.1, 0.95)
        score, _ = eval_oof(
            mats_rich, y_dev,
            lambda fi, X_tr, X_va, y_tr_c: ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000).fit(X_tr, y_tr_c).predict(X_va),
        )
        return score

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=47))
    st.optimize(obj_enet, n_trials=25)
    bp = st.best_params
    sc, oof = eval_oof(
        mats_rich, y_dev,
        lambda fi, X_tr, X_va, y_tr_c: ElasticNet(alpha=bp["alpha"], l1_ratio=bp["l1_ratio"], max_iter=5000).fit(X_tr, y_tr_c).predict(X_va),
    )
    best_params["ElasticNet_Eng_Inter"] = bp
    oof_dict["ElasticNet_Eng_Inter"] = oof
    print(f"6. ElasticNet_Eng_Inter   : {sc:.3f}% | {bp}", flush=True)

    # ------------------------------------------------------------------
    # 7. Robust L2+Huber Loss Linear (on Lasso-screened or full rich features)
    # ------------------------------------------------------------------
    def obj_huber(trial):
        alpha = trial.suggest_float("alpha", 200.0, 20000.0, log=True)
        epsilon = trial.suggest_float("epsilon", 1.05, 1.6)
        use_lasso_screen = trial.suggest_categorical("use_lasso_screen", [False, True])

        def fp(fi, X_tr, X_va, y_tr_c):
            if use_lasso_screen:
                las = Lasso(alpha=1.5e-3, max_iter=4000).fit(X_tr, y_tr_c)
                sel = np.where(np.abs(las.coef_) > 1e-6)[0]
                if len(sel) < 10:
                    sel = np.arange(X_tr.shape[1])
                return HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=1000).fit(X_tr[:, sel], y_tr_c).predict(X_va[:, sel])
            return HuberRegressor(alpha=alpha, epsilon=epsilon, max_iter=1000).fit(X_tr, y_tr_c).predict(X_va)

        score, _ = eval_oof(mats_rich, y_dev, fp)
        return score

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=48))
    st.optimize(obj_huber, n_trials=20)
    bp = st.best_params

    def fp_huber(fi, X_tr, X_va, y_tr_c):
        if bp["use_lasso_screen"]:
            las = Lasso(alpha=1.5e-3, max_iter=4000).fit(X_tr, y_tr_c)
            sel = np.where(np.abs(las.coef_) > 1e-6)[0]
            return HuberRegressor(alpha=bp["alpha"], epsilon=bp["epsilon"], max_iter=1000).fit(X_tr[:, sel], y_tr_c).predict(X_va[:, sel])
        return HuberRegressor(alpha=bp["alpha"], epsilon=bp["epsilon"], max_iter=1000).fit(X_tr, y_tr_c).predict(X_va)

    sc, oof = eval_oof(mats_rich, y_dev, fp_huber)
    best_params["Huber_Eng_Inter"] = bp
    oof_dict["Huber_Eng_Inter"] = oof
    print(f"7. Huber_Eng_Inter        : {sc:.3f}% | {bp}", flush=True)

    # Save results
    with open(CACHE_DIR / "best_linear_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    np.savez(CACHE_DIR / "oof_preds_dev_linear.npz", **oof_dict)

    print(f"\n=== Tuned Explicit Linear Models 5-Fold OOF Summary ({time.time() - t0:.1f}s) ===")
    for k, v in sorted(oof_dict.items(), key=lambda x: mape(y_dev, x[1])):
        print(f"  {k:26s}: {mape(y_dev, v):.3f}%")


if __name__ == "__main__":
    main()
