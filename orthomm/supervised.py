"""Leak-free nested supervised compression: Direct OOF, FWL Double-Residual, Procrustes LightTAR Reg-PLS & kappa scaling."""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from orthomm.rofe import _r2_remove_mean_bias, fit_transform_rofe_pca

RIDGE_ALPHAS = np.logspace(-2, 5, 15)


def _make_cv_splitter(
    y: np.ndarray,
    task: str,
    groups: np.ndarray | None,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build strictly deterministic train/val folds supporting binary, multiclass (up to 160 classes), regression, and groups."""
    n = len(y)
    k = max(2, min(int(n_splits), n))

    if groups is not None:
        uniq_g = np.unique(groups)
        k_g = max(2, min(k, len(uniq_g)))
        if task in ("binary", "multiclass"):
            try:
                sgk = StratifiedGroupKFold(n_splits=k_g, shuffle=True, random_state=seed)
                splits = list(sgk.split(np.zeros((n, 1)), y, groups))
                if all(len(tr) > 0 and len(va) > 0 for tr, va in splits):
                    return splits
            except Exception:
                pass
        gk = GroupKFold(n_splits=k_g)
        return list(gk.split(np.zeros((n, 1)), y, groups))

    if task in ("binary", "multiclass"):
        _, counts = np.unique(y, return_counts=True)
        min_count = int(counts.min()) if len(counts) > 0 else 0
        if min_count >= 2:
            k_s = min(k, min_count)
            skf = StratifiedKFold(n_splits=k_s, shuffle=True, random_state=seed)
            return list(skf.split(np.zeros((n, 1)), y))

    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    return list(kf.split(np.zeros((n, 1))))


def _prep_tabular_numeric(
    X_tr: np.ndarray | None,
    X_te: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sanitize and standardize numeric tabular covariates strictly on train."""
    if X_tr is None or np.asarray(X_tr).size == 0 or np.asarray(X_tr).ndim != 2 or np.asarray(X_tr).shape[1] == 0:
        n_tr = 0 if X_tr is None else len(X_tr)
        n_te = 0 if X_te is None else len(X_te)
        return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_te, 0), dtype=np.float64)

    X_tr_a = np.asarray(X_tr, dtype=np.float64).copy()
    X_te_a = np.asarray(X_te, dtype=np.float64).copy()
    # Median impute strictly from train
    col_med = np.nanmedian(X_tr_a, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    tr_bad = ~np.isfinite(X_tr_a)
    te_bad = ~np.isfinite(X_te_a)
    if tr_bad.any():
        X_tr_a[tr_bad] = np.take(col_med, np.where(tr_bad)[1])
    if te_bad.any():
        X_te_a[te_bad] = np.take(col_med, np.where(te_bad)[1])

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_a)
    X_te_s = scaler.transform(X_te_a)
    X_tr_s = np.nan_to_num(X_tr_s, nan=0.0, posinf=0.0, neginf=0.0)
    X_te_s = np.nan_to_num(X_te_s, nan=0.0, posinf=0.0, neginf=0.0)
    return X_tr_s, X_te_s


def _solve_ridge_cov(Z_c: np.ndarray, rhs: np.ndarray, gamma: float) -> np.ndarray:
    """Solve ((1/n) Z_c^T Z_c + gamma I_d) w = rhs stably using primal or Woodbury dual."""
    n, d = Z_c.shape
    gamma = max(float(gamma), 1e-6)
    if n >= d:
        A = (Z_c.T @ Z_c) / max(n, 1)
        A[np.diag_indices(d)] += gamma
        try:
            return np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(A, rhs, rcond=None)[0]
    else:
        # Woodbury: ( (1/n) Z^T Z + g I )^{-1} v = (1/g) (v - (1/n) Z^T (I_n + (1/(n g)) Z Z^T)^{-1} Z v)
        M = (Z_c @ Z_c.T) / (max(n, 1) * gamma)
        M[np.diag_indices(n)] += 1.0
        Zv = Z_c @ rhs
        try:
            u = np.linalg.solve(M, Zv)
        except np.linalg.LinAlgError:
            u = np.linalg.lstsq(M, Zv, rcond=None)[0]
        return (rhs - (Z_c.T @ u) / max(n, 1)) / gamma


def _fit_lighttar_rpls(
    Z: np.ndarray,
    y: np.ndarray,
    s: int = 3,
    gamma: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """LightTAR Eq. 2 input-variance-regularized PLS (gamma = 60/n default).

    Supports both continuous 1D targets and standardized 2D multi-output / multiclass
    one-hot targets Y. Returns (W, z_mean) where W has shape (d, s_eff) with
    orthonormal columns suitable for Procrustes alignment across CV folds.
    """
    Z = np.asarray(Z, dtype=np.float64)
    n, d = Z.shape
    z_mean = Z.mean(axis=0)
    Z_c = Z - z_mean

    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim == 1:
        Y_c = y_arr.reshape(-1, 1)
    else:
        Y_c = y_arr.copy()
    Y_c = Y_c - Y_c.mean(axis=0, keepdims=True)
    y_std = Y_c.std(axis=0, keepdims=True)
    Y_c = np.where(y_std > 1e-12, Y_c / np.where(y_std > 1e-12, y_std, 1.0), 0.0)

    if gamma is None:
        gamma = 60.0 / max(n, 1)

    s_eff = min(int(s), d, max(1, n - 1))
    W_cols: list[np.ndarray] = []
    Z_cur = Z_c.copy()
    Y_cur = Y_c.copy()

    for _ in range(s_eff):
        C = (Z_cur.T @ Y_cur) / max(n, 1)  # (d, q)
        if C.shape[1] == 1:
            v = C[:, 0]
        else:
            # Top left singular vector of cross-covariance
            try:
                U, _, _ = np.linalg.svd(C, full_matrices=False)
                v = U[:, 0]
            except np.linalg.LinAlgError:
                v = C.mean(axis=1)

        if float(np.linalg.norm(v)) < 1e-12:
            # Fallback to leading residual variance direction
            try:
                _, _, Vt = np.linalg.svd(Z_cur, full_matrices=False)
                w = Vt[0]
            except np.linalg.LinAlgError:
                w = np.zeros(d, dtype=np.float64)
                w[min(len(W_cols), d - 1)] = 1.0
        else:
            w = _solve_ridge_cov(Z_cur, v, gamma=gamma)

        # Modified Gram-Schmidt orthogonalization against previous directions
        for prev in W_cols:
            w = w - float(np.dot(w, prev)) * prev
        norm_w = float(np.linalg.norm(w))
        if norm_w < 1e-12:
            # Deterministic orthogonal unit fallback
            w = np.zeros(d, dtype=np.float64)
            for idx in range(d):
                cand = np.zeros(d, dtype=np.float64)
                cand[idx] = 1.0
                for prev in W_cols:
                    cand = cand - float(np.dot(cand, prev)) * prev
                cn = float(np.linalg.norm(cand))
                if cn > 1e-8:
                    w = cand / cn
                    break
        else:
            w = w / norm_w

        W_cols.append(w)

        # Deflate Z_cur and Y_cur along t = Z_cur @ w
        t = Z_cur @ w
        denom = float(np.dot(t, t)) + 1e-12
        Z_cur = Z_cur - np.outer(t, (t @ Z_cur) / denom)
        Y_cur = Y_cur - np.outer(t, (t @ Y_cur) / denom)

    W = np.column_stack(W_cols) if W_cols else np.zeros((d, 0), dtype=np.float64)
    return W, z_mean


def _train_cov_kappa(
    E_tr_centered: np.ndarray,
    weight_list: list[np.ndarray],
    shrinkage: float | None = None,
    eps: float = 1e-12,
) -> float:
    """Purely training-derived, batch-invariant variance-matching factor kappa.

    For K inner-fold linear projectors w_1..w_K applied to independent test points
    via their average w_bar = mean(w_m), Var(x_test^T w_bar) = w_bar^T Sigma w_bar
    is systematically smaller than the OOF variance (1/K) sum_m w_m^T Sigma w_m.
    Estimating Sigma strictly from E_tr_centered with Ledoit-Wolf-style isotropic
    shrinkage (important when d >= n) gives a test-batch-invariant scalar kappa
    that works identically for N_test = 1 or N_test = 10,000.
    """
    if not weight_list:
        return 1.0

    E_c = np.asarray(E_tr_centered, dtype=np.float64)
    n, d = E_c.shape
    W = np.stack([np.asarray(w, dtype=np.float64).ravel() for w in weight_list], axis=0)  # (K, d)
    w_bar = W.mean(axis=0)

    # Adaptive shrinkage alpha in [0.05, 0.5] when d/n is high so Sigma_hat is well-conditioned
    if shrinkage is None:
        alpha = float(np.clip(d / (d + max(n, 1) * 4.0), 0.05, 0.50))
    else:
        alpha = float(np.clip(shrinkage, 0.0, 1.0))

    # Avoid forming (d, d) matrix: w^T Sigma_hat w = (1-a) * Var(E_c w) + a * tr_bar * ||w||^2
    tr_bar = float(np.sum(E_c * E_c) / max((n - 1) * d, 1))
    proj_folds = E_c @ W.T  # (n, K)
    var_emp_folds = np.sum(proj_folds * proj_folds, axis=0) / max(n - 1, 1)
    norm2_folds = np.sum(W * W, axis=1)
    v_folds = (1.0 - alpha) * var_emp_folds + alpha * tr_bar * norm2_folds
    v_fold_mean = float(np.mean(v_folds))

    proj_bar = E_c @ w_bar
    var_emp_bar = float(np.dot(proj_bar, proj_bar) / max(n - 1, 1))
    norm2_bar = float(np.dot(w_bar, w_bar))
    v_bar = (1.0 - alpha) * var_emp_bar + alpha * tr_bar * norm2_bar

    if v_bar <= eps or v_fold_mean <= eps:
        return 1.0
    kappa = float(np.sqrt((v_fold_mean + eps) / (v_bar + eps)))
    return float(np.clip(kappa, 0.5, 5.0))


def _fit_ridge_1d_or_multi(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit RidgeCV on (X_tr, y_tr) and return (val_pred, coef_matrix, intercept)."""
    y_arr = np.asarray(y_tr, dtype=np.float64)
    model = RidgeCV(alphas=RIDGE_ALPHAS)
    model.fit(X_tr, y_arr)
    pred = np.asarray(model.predict(X_val), dtype=np.float64)
    coef = np.asarray(model.coef_, dtype=np.float64)
    intercept = np.asarray(model.intercept_, dtype=np.float64)
    return pred, coef, intercept


def _fit_tabular_inner_oof(
    X_tab_tr: np.ndarray,
    y_tr: np.ndarray,
    task: str,
    groups: np.ndarray | None,
    seed: int,
    classes: np.ndarray | None = None,
) -> np.ndarray:
    """4-fold inner-inner CV tabular predictor for FWL target residualization."""
    n = len(y_tr)
    p = X_tab_tr.shape[1]

    if p == 0:
        if task == "regression":
            return np.full(n, float(np.mean(y_tr)), dtype=np.float64)
        elif task == "binary":
            p1 = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
            return np.full(n, p1, dtype=np.float64)
        else:
            C = len(classes) if classes is not None else int(np.max(y_tr) + 1)
            probs = np.zeros((n, C), dtype=np.float64)
            for idx, c in enumerate(classes if classes is not None else np.arange(C)):
                probs[:, idx] = float(np.mean(y_tr == c))
            return probs

    splits = _make_cv_splitter(y_tr, task=task, groups=groups, n_splits=4, seed=seed)
    use_hgb = n >= 250 and (task != "multiclass" or (classes is not None and len(classes) <= 20))

    if task == "regression":
        oof = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in splits:
            if use_hgb:
                m = HistGradientBoostingRegressor(
                    max_depth=3, max_iter=60, min_samples_leaf=20, l2_regularization=1.0, random_state=seed
                )
                m.fit(X_tab_tr[tr_i], y_tr[tr_i])
                oof[va_i] = m.predict(X_tab_tr[va_i])
            else:
                m = RidgeCV(alphas=RIDGE_ALPHAS)
                m.fit(X_tab_tr[tr_i], y_tr[tr_i])
                oof[va_i] = m.predict(X_tab_tr[va_i])
        return oof

    elif task == "binary":
        oof = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in splits:
            if len(np.unique(y_tr[tr_i])) < 2:
                oof[va_i] = float(np.mean(y_tr[tr_i]))
                continue
            if use_hgb:
                m = HistGradientBoostingClassifier(
                    max_depth=3, max_iter=60, min_samples_leaf=20, l2_regularization=1.0, random_state=seed
                )
                m.fit(X_tab_tr[tr_i], y_tr[tr_i])
                oof[va_i] = m.predict_proba(X_tab_tr[va_i])[:, 1]
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m = LogisticRegression(C=1.0, max_iter=300, random_state=seed)
                    m.fit(X_tab_tr[tr_i], y_tr[tr_i])
                    oof[va_i] = m.predict_proba(X_tab_tr[va_i])[:, 1]
        return np.clip(oof, 1e-6, 1.0 - 1e-6)

    else:
        assert classes is not None
        C = len(classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        oof = np.zeros((n, C), dtype=np.float64)
        for tr_i, va_i in splits:
            uniq = np.unique(y_tr[tr_i])
            if len(uniq) < 2:
                for u in uniq:
                    oof[va_i, class_to_idx[u]] = 1.0
                continue
            if use_hgb:
                m = HistGradientBoostingClassifier(
                    max_depth=3, max_iter=50, min_samples_leaf=20, l2_regularization=1.0, random_state=seed
                )
                m.fit(X_tab_tr[tr_i], y_tr[tr_i])
                p_va = m.predict_proba(X_tab_tr[va_i])
                for j, c_val in enumerate(m.classes_):
                    if c_val in class_to_idx:
                        oof[va_i, class_to_idx[c_val]] = p_va[:, j]
            else:
                # Multi-output Ridge on one-hot targets is fast & scales cleanly up to 160 classes
                Y_oh = np.zeros((len(tr_i), C), dtype=np.float64)
                for r_idx, yv in enumerate(y_tr[tr_i]):
                    Y_oh[r_idx, class_to_idx[yv]] = 1.0
                m = RidgeCV(alphas=RIDGE_ALPHAS)
                m.fit(X_tab_tr[tr_i], Y_oh)
                raw = np.clip(m.predict(X_tab_tr[va_i]), 1e-4, 1.0)
                raw = raw / raw.sum(axis=1, keepdims=True)
                oof[va_i] = raw
        return oof


def fit_transform_nested_supervised_block(
    X_tab_tr: np.ndarray | None,
    X_tab_te: np.ndarray | None,
    E_tr: np.ndarray,
    E_te: np.ndarray,
    y_tr: np.ndarray,
    task: str,
    groups_tr: np.ndarray | None = None,
    n_splits: int = 5,
    s_pls: int = 2,
    seed: int = 42,
    apply_r2: bool = True,
    return_diagnostics: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Leak-free nested supervised compression block:
    1. Direct Nested OOF Linear Probe (RidgeCV / LogRegCV log-odds / RoFE-PCA(3) multiclass log-odds)
    2. Double-Residualized (FWL) Probe: tabular 4-fold inner-inner CV residual r +
       embedding orthogonalization Z_perp = Z - E_hat[Z|X_tab] -> RidgeCV(Z_perp, r)
    3. Procrustes-Aligned Nested OOF LightTAR Reg-PLS on Z_perp -> r
    4. Exact training-derived kappa variance matching applied to every test column.
    """
    E_tr_a = np.asarray(E_tr, dtype=np.float64)
    E_te_a = np.asarray(E_te, dtype=np.float64)
    y_tr_a = np.asarray(y_tr)
    n_tr, d = E_tr_a.shape
    n_te = E_te_a.shape[0]

    if d == 0 or n_tr < 6:
        empty_tr = np.zeros((n_tr, 0), dtype=np.float32)
        empty_te = np.zeros((n_te, 0), dtype=np.float32)
        if return_diagnostics:
            return empty_tr, empty_te, {"kappa_direct": 1.0, "kappa_fwl": 1.0, "kappa_pls": []}
        return empty_tr, empty_te

    if apply_r2:
        Z_tr_raw, Z_te_raw, _ = _r2_remove_mean_bias(E_tr_a, E_te_a)
    else:
        Z_tr_raw, Z_te_raw = E_tr_a.copy(), E_te_a.copy()

    # Standardize embeddings strictly on train for stable linear & PLS regularization
    e_scaler = StandardScaler()
    Z_tr = np.nan_to_num(e_scaler.fit_transform(Z_tr_raw), nan=0.0, posinf=0.0, neginf=0.0)
    Z_te = np.nan_to_num(e_scaler.transform(Z_te_raw), nan=0.0, posinf=0.0, neginf=0.0)

    X_tab_tr_s, X_tab_te_s = _prep_tabular_numeric(
        X_tab_tr if X_tab_tr is not None else np.zeros((n_tr, 0)),
        X_tab_te if X_tab_te is not None else np.zeros((n_te, 0)),
    )
    has_tab = X_tab_tr_s.shape[1] > 0

    classes: np.ndarray | None = None
    if task == "multiclass":
        classes = np.unique(y_tr_a)
        C = len(classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}
    elif task == "binary":
        uniq_bin = np.unique(y_tr_a)
        classes = np.array([0, 1])
        C = 2
        if len(uniq_bin) >= 2:
            y_tr_a = (y_tr_a == uniq_bin[-1]).astype(np.int64)
        else:
            y_tr_a = np.zeros(len(y_tr_a), dtype=np.int64)
    else:
        C = 1
        y_tr_a = y_tr_a.astype(np.float64)

    splits = _make_cv_splitter(y_tr_a, task=task, groups=groups_tr, n_splits=n_splits, seed=seed)
    K = len(splits)

    # ------------------------------------------------------------------
    # Component 1: Direct Nested OOF Linear Probe
    # ------------------------------------------------------------------
    if task == "regression":
        direct_oof = np.zeros((n_tr, 1), dtype=np.float64)
        direct_weights: list[np.ndarray] = []
        direct_intercepts: list[float] = []
        for tr_i, va_i in splits:
            mu_f = Z_tr[tr_i].mean(axis=0)
            pred, coef, intercept = _fit_ridge_1d_or_multi(Z_tr[tr_i] - mu_f, y_tr_a[tr_i], Z_tr[va_i] - mu_f)
            # Store zero-intercept fold projection (eliminates fold-mean negative-correlation artifact)
            direct_oof[va_i, 0] = (Z_tr[va_i] - mu_f) @ coef.ravel()
            direct_weights.append(coef.ravel())
            direct_intercepts.append(float(intercept))
        w_bar = np.mean(direct_weights, axis=0)
        b_bar = float(np.mean(direct_intercepts))
        direct_oof[:, 0] += b_bar
        kappa_direct = _train_cov_kappa(Z_tr - Z_tr.mean(axis=0), direct_weights)
        raw_te_centered = (Z_te - Z_tr.mean(axis=0)) @ w_bar
        direct_te = (b_bar + kappa_direct * raw_te_centered).reshape(-1, 1)

    elif task == "binary":
        direct_oof = np.zeros((n_tr, 1), dtype=np.float64)
        direct_weights = []
        direct_intercepts = []
        for fold_idx, (tr_i, va_i) in enumerate(splits):
            if len(np.unique(y_tr_a[tr_i])) < 2:
                direct_oof[va_i, 0] = 0.0
                direct_weights.append(np.zeros(d, dtype=np.float64))
                direct_intercepts.append(0.0)
                continue
            mu_f = Z_tr[tr_i].mean(axis=0)
            c_grid = np.logspace(-3, 2, 5) if len(tr_i) > 1000 else np.logspace(-3, 2, 8)
            lrcv_params = inspect.signature(LogisticRegressionCV.__init__).parameters
            lrcv_kwargs: dict[str, Any] = {
                "Cs": c_grid,
                "cv": min(3, int(np.bincount(y_tr_a[tr_i]).min())) if int(np.bincount(y_tr_a[tr_i]).min()) >= 2 else 2,
                "solver": "lbfgs",
                "tol": 1e-3 if len(tr_i) > 1000 else 1e-4,
                "max_iter": 150 if len(tr_i) > 1000 else 300,
                "scoring": "neg_log_loss",
                "random_state": seed + fold_idx,
            }
            if "l1_ratios" in lrcv_params:
                lrcv_kwargs["l1_ratios"] = (0.0,)
            if "use_legacy_attributes" in lrcv_params:
                lrcv_kwargs["use_legacy_attributes"] = False
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = LogisticRegressionCV(**lrcv_kwargs)
                clf.fit(Z_tr[tr_i] - mu_f, y_tr_a[tr_i])
            w_m = clf.coef_.ravel().astype(np.float64)
            b_m = float(clf.intercept_.ravel()[0])
            direct_oof[va_i, 0] = (Z_tr[va_i] - mu_f) @ w_m
            direct_weights.append(w_m)
            direct_intercepts.append(b_m)
        w_bar = np.mean(direct_weights, axis=0)
        b_bar = float(np.mean(direct_intercepts))
        direct_oof[:, 0] += b_bar
        kappa_direct = _train_cov_kappa(Z_tr - Z_tr.mean(axis=0), direct_weights)
        raw_te_centered = (Z_te - Z_tr.mean(axis=0)) @ w_bar
        direct_te = (b_bar + kappa_direct * raw_te_centered).reshape(-1, 1)

    else:
        # Multiclass (supports up to 160 classes cleanly via multi-output RidgeCV log-odds surrogate)
        assert classes is not None
        Y_oh_all = np.zeros((n_tr, C), dtype=np.float64)
        for i, yv in enumerate(y_tr_a):
            Y_oh_all[i, class_to_idx[yv]] = 1.0
        direct_oof_full = np.zeros((n_tr, C), dtype=np.float64)
        direct_W_list: list[np.ndarray] = []
        direct_b_list: list[np.ndarray] = []
        for tr_i, va_i in splits:
            pred, coef, intercept = _fit_ridge_1d_or_multi(Z_tr[tr_i], Y_oh_all[tr_i], Z_tr[va_i])
            # Center per-row scores like log-odds
            direct_oof_full[va_i] = pred
            direct_W_list.append(coef.T)  # (d, C)
            direct_b_list.append(intercept.ravel())
        W_bar = np.mean(direct_W_list, axis=0)  # (d, C)
        b_bar = np.mean(direct_b_list, axis=0)  # (C,)
        # Apply per-class kappa variance matching
        direct_te_full = np.zeros((n_te, C), dtype=np.float64)
        kappas_mc = []
        z_mu = Z_tr.mean(axis=0)
        for c_idx in range(C):
            k_c = _train_cov_kappa(Z_tr, [Wm[:, c_idx] for Wm in direct_W_list])
            kappas_mc.append(k_c)
            direct_te_full[:, c_idx] = (
                b_bar[c_idx]
                + float(z_mu @ W_bar[:, c_idx])
                + k_c * ((Z_te - z_mu) @ W_bar[:, c_idx])
            )
        kappa_direct = float(np.mean(kappas_mc))
        if C > 6:
            direct_oof, direct_te = fit_transform_rofe_pca(
                direct_oof_full, direct_te_full, k=3, scale_before_pca=True, seed=seed, apply_r2=False, apply_haar=True
            )
            direct_oof = direct_oof.astype(np.float64)
            direct_te = direct_te.astype(np.float64)
        else:
            direct_oof = direct_oof_full
            direct_te = direct_te_full

    # ------------------------------------------------------------------
    # Component 2 & 3: Double-Residualized (FWL) Probe + Procrustes LightTAR Reg-PLS
    # ------------------------------------------------------------------
    s_eff = min(int(s_pls), d, max(1, n_tr - 2))
    fwl_oof_cols = 1 if task in ("regression", "binary") else C
    fwl_oof_full = np.zeros((n_tr, fwl_oof_cols), dtype=np.float64)
    fwl_W_list: list[np.ndarray] = []
    fwl_b_list: list[np.ndarray] = []

    pls_oof = np.zeros((n_tr, s_eff), dtype=np.float64)
    pls_W_aligned_list: list[np.ndarray] = []
    pls_anchor_W: np.ndarray | None = None

    # Store full-train orthogonalized Z_te using fold-averaged embedding residualizer
    Z_perp_tr_full = np.zeros_like(Z_tr)
    Z_perp_te_accum = np.zeros_like(Z_te)

    for fold_idx, (tr_i, va_i) in enumerate(splits):
        # 2a. Tabular target residual r on tr_i via 4-fold inner-inner CV (zero self-overfitting!)
        g_sub = groups_tr[tr_i] if groups_tr is not None else None
        y_tab_hat = _fit_tabular_inner_oof(
            X_tab_tr_s[tr_i], y_tr_a[tr_i], task=task, groups=g_sub, seed=seed + 100 + fold_idx, classes=classes
        )
        if task == "regression":
            r_tr = (y_tr_a[tr_i] - y_tab_hat).reshape(-1, 1)
        elif task == "binary":
            r_tr = (y_tr_a[tr_i].astype(np.float64) - y_tab_hat).reshape(-1, 1)
        else:
            assert classes is not None
            Y_oh_sub = np.zeros((len(tr_i), C), dtype=np.float64)
            for row_j, yv in enumerate(y_tr_a[tr_i]):
                Y_oh_sub[row_j, class_to_idx[yv]] = 1.0
            r_tr = Y_oh_sub - y_tab_hat

        # 2b. Embedding orthogonalization: Z_perp = Z - E_hat[Z | X_tab] fitted strictly on tr_i
        if has_tab:
            emb_orth = RidgeCV(alphas=RIDGE_ALPHAS)
            emb_orth.fit(X_tab_tr_s[tr_i], Z_tr[tr_i])
            Z_perp_tr_fold = Z_tr[tr_i] - emb_orth.predict(X_tab_tr_s[tr_i])
            Z_perp_va_fold = Z_tr[va_i] - emb_orth.predict(X_tab_tr_s[va_i])
            Z_perp_te_fold = Z_te - emb_orth.predict(X_tab_te_s)
        else:
            z_fold_mu = Z_tr[tr_i].mean(axis=0, keepdims=True)
            Z_perp_tr_fold = Z_tr[tr_i] - z_fold_mu
            Z_perp_va_fold = Z_tr[va_i] - z_fold_mu
            Z_perp_te_fold = Z_te - z_fold_mu

        Z_perp_tr_full[va_i] = Z_perp_va_fold
        Z_perp_te_accum += Z_perp_te_fold / K

        # 2c. FWL Probe: RidgeCV(Z_perp_tr_fold, r_tr)
        zp_f_mu = Z_perp_tr_fold.mean(axis=0)
        fwl_model = RidgeCV(alphas=RIDGE_ALPHAS)
        if fwl_oof_cols == 1:
            fwl_model.fit(Z_perp_tr_fold - zp_f_mu, r_tr[:, 0])
            fwl_oof_full[va_i, 0] = (Z_perp_va_fold - zp_f_mu) @ fwl_model.coef_.ravel()
            fwl_W_list.append(fwl_model.coef_.reshape(d, 1))
            fwl_b_list.append(np.array([float(fwl_model.intercept_)]))
        else:
            fwl_model.fit(Z_perp_tr_fold - zp_f_mu, r_tr)
            fwl_oof_full[va_i] = (Z_perp_va_fold - zp_f_mu) @ fwl_model.coef_.T
            fwl_W_list.append(fwl_model.coef_.T)  # (d, C)
            fwl_b_list.append(np.asarray(fwl_model.intercept_, dtype=np.float64).ravel())

        # 3. Procrustes-Aligned LightTAR Reg-PLS on (Z_perp_tr_fold -> r_tr)
        if s_eff > 0:
            W_m, zp_mu = _fit_lighttar_rpls(Z_perp_tr_fold, r_tr, s=s_eff)
            if pls_anchor_W is None:
                pls_anchor_W = W_m.copy()
                W_m_aligned = W_m.copy()
            else:
                Q_align, _ = orthogonal_procrustes(W_m, pls_anchor_W)
                W_m_aligned = W_m @ Q_align
            pls_oof[va_i] = (Z_perp_va_fold - zp_mu) @ W_m_aligned
            pls_W_aligned_list.append(W_m_aligned)

    # Aggregate FWL test projections with kappa variance matching on Z_perp_tr_full
    Z_perp_centered = Z_perp_tr_full - Z_perp_tr_full.mean(axis=0, keepdims=True)
    zp_mu_all = Z_perp_tr_full.mean(axis=0)
    fwl_W_bar = np.mean(fwl_W_list, axis=0)  # (d, fwl_oof_cols)
    fwl_b_bar = np.mean(fwl_b_list, axis=0)  # (fwl_oof_cols,)
    fwl_oof_full += fwl_b_bar[None, :]
    fwl_te_full = np.zeros((n_te, fwl_oof_cols), dtype=np.float64)
    kappas_fwl = []
    for j in range(fwl_oof_cols):
        k_j = _train_cov_kappa(Z_perp_centered, [Wm[:, j] for Wm in fwl_W_list])
        kappas_fwl.append(k_j)
        fwl_te_full[:, j] = fwl_b_bar[j] + k_j * ((Z_perp_te_accum - zp_mu_all) @ fwl_W_bar[:, j])
    kappa_fwl = float(np.mean(kappas_fwl))

    if task == "multiclass" and C > 6:
        fwl_oof, fwl_te = fit_transform_rofe_pca(
            fwl_oof_full, fwl_te_full, k=3, scale_before_pca=True, seed=seed + 7, apply_r2=False, apply_haar=True
        )
        fwl_oof = fwl_oof.astype(np.float64)
        fwl_te = fwl_te.astype(np.float64)
    else:
        fwl_oof = fwl_oof_full
        fwl_te = fwl_te_full

    # Aggregate Procrustes-Aligned LightTAR PLS test projections with per-column kappa scaling
    kappas_pls: list[float] = []
    if s_eff > 0 and pls_W_aligned_list:
        pls_W_bar = np.mean(pls_W_aligned_list, axis=0)  # (d, s_eff)
        pls_te = np.zeros((n_te, s_eff), dtype=np.float64)
        for j in range(s_eff):
            k_p = _train_cov_kappa(Z_perp_centered, [Wm[:, j] for Wm in pls_W_aligned_list])
            kappas_pls.append(k_p)
            pls_te[:, j] = k_p * ((Z_perp_te_accum - zp_mu_all) @ pls_W_bar[:, j])
    else:
        pls_te = np.zeros((n_te, 0), dtype=np.float64)

    out_tr = np.hstack([direct_oof, fwl_oof, pls_oof]).astype(np.float32)
    out_te = np.hstack([direct_te, fwl_te, pls_te]).astype(np.float32)
    out_tr = np.nan_to_num(out_tr, nan=0.0, posinf=0.0, neginf=0.0)
    out_te = np.nan_to_num(out_te, nan=0.0, posinf=0.0, neginf=0.0)

    if return_diagnostics:
        diag = {
            "kappa_direct": kappa_direct,
            "kappa_fwl": kappa_fwl,
            "kappa_pls": kappas_pls,
            "direct_cols": direct_oof.shape[1],
            "fwl_cols": fwl_oof.shape[1],
            "pls_cols": pls_oof.shape[1],
            "direct_oof": direct_oof,
            "direct_te": direct_te,
            "fwl_oof": fwl_oof,
            "fwl_te": fwl_te,
            "pls_oof": pls_oof,
            "pls_te": pls_te,
        }
        return out_tr, out_te, diag
    return out_tr, out_te
