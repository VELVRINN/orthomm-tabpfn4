"""Stage 1 quality gates, Stage 2 Adaptive Column Budget Law, and Stage 3 Nadeau-Bengio Inner-CV Lift Gate."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error

from orthomm.rofe import _l2_normalize_rows
from orthomm.supervised import RIDGE_ALPHAS, _make_cv_splitter, _prep_tabular_numeric


def classify_text_column_regime(texts_tr: list[str] | np.ndarray) -> dict[str, Any]:
    """Stage 1 pre-extraction text gate: Grinsztajn < 3,000 unique dirty-category vs free-text detector."""
    cleaned: list[str] = []
    for val in texts_tr:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        s = str(val).strip()
        if s and s.lower() not in ("nan", "none", "null"):
            cleaned.append(s)

    n_total = len(texts_tr)
    n_nonnull = len(cleaned)
    if n_nonnull == 0:
        return {
            "n_total": n_total,
            "n_nonnull": 0,
            "n_unique": 0,
            "unique_ratio": 0.0,
            "median_chars": 0.0,
            "median_words": 0.0,
            "regime": "empty",
            "recommend_char_ngram": False,
        }

    uniq = set(cleaned)
    n_unique = len(uniq)
    unique_ratio = n_unique / max(n_nonnull, 1)
    char_lens = np.array([len(s) for s in cleaned], dtype=np.float64)
    word_lens = np.array([len(s.split()) for s in cleaned], dtype=np.float64)
    med_chars = float(np.median(char_lens))
    med_words = float(np.median(word_lens))

    if n_unique < 3000 and med_words <= 4.0 and med_chars <= 40.0:
        regime = "dirty_category"
        recommend_char_ngram = True
    elif med_words <= 2.0 and med_chars <= 24.0:
        regime = "short_code"
        recommend_char_ngram = True
    else:
        regime = "free_text"
        recommend_char_ngram = False

    return {
        "n_total": n_total,
        "n_nonnull": n_nonnull,
        "n_unique": n_unique,
        "unique_ratio": round(unique_ratio, 4),
        "median_chars": round(med_chars, 2),
        "median_words": round(med_words, 2),
        "regime": regime,
        "recommend_char_ngram": recommend_char_ngram,
    }


def detect_placeholder_cluster(
    E_tr: np.ndarray,
    sim_threshold: float = 0.995,
    cluster_frac_threshold: float = 0.40,
    max_probe: int = 1024,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 1 pre-extraction embedding gate: detect > 40% near-duplicate placeholder clusters (s_max > 0.995)."""
    E_a = np.asarray(E_tr, dtype=np.float64)
    n = E_a.shape[0]
    if n < 4 or E_a.shape[1] == 0:
        return {"placeholder_frac": 0.0, "is_placeholder_dominated": False}

    rng = np.random.default_rng(seed)
    if n > max_probe:
        idx = rng.choice(n, size=max_probe, replace=False)
        U = _l2_normalize_rows(E_a[idx]).astype(np.float32)
    else:
        U = _l2_normalize_rows(E_a).astype(np.float32)

    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    s_max = np.max(S, axis=1)
    frac = float(np.mean(s_max > sim_threshold))
    return {
        "placeholder_frac": round(frac, 4),
        "is_placeholder_dominated": bool(frac > cluster_frac_threshold),
    }


def compute_adaptive_budget(
    n_train: int,
    p_tab: int,
    task: str = "binary",
    n_classes: int = 2,
) -> dict[str, int]:
    """Stage 2 Adaptive Column Budget Law for TabPFN-4 multimodal fusion.

    k_N   = clip(floor(4 * log2(max(N_train, 64) / 32)), 4, 32)
    k_att = clip(ceil(max(6, 0.75 * p_tab)), 6, 32)
    k_total = min(k_N, k_att)
    Allocates supervised/geometric core (4/6/8 slots) + remaining slots to R2 + RoFE-PCA.
    """
    k_N = int(np.clip(np.floor(4.0 * np.log2(max(int(n_train), 64) / 32.0)), 4, 32))
    k_att = int(np.clip(np.ceil(max(6.0, 0.75 * max(int(p_tab), 0))), 6, 32))
    k_total = int(min(k_N, k_att))

    if k_total <= 8:
        k_core = min(4, k_total)
    elif k_total <= 14:
        k_core = min(6, k_total)
    else:
        k_core = min(8, k_total)

    # For multiclass with >6 classes, core needs up to 8 slots (RoFE-3 direct + RoFE-3 FWL + PLS/kNN)
    if task == "multiclass" and n_classes > 6:
        k_core = min(max(k_core, 6), k_total)

    k_rofe = max(0, k_total - k_core)
    return {
        "k_N": k_N,
        "k_att": k_att,
        "k_total": k_total,
        "k_core": k_core,
        "k_rofe": k_rofe,
    }


def nadeau_bengio_corrected_se(
    deltas: np.ndarray,
    n_train_fold: float,
    n_val_fold: float,
) -> float:
    """Nadeau & Bengio (2003) resampled/CV variance-corrected standard error."""
    d_arr = np.asarray(deltas, dtype=np.float64)
    K = len(d_arr)
    if K < 2:
        return 0.0
    var_s = float(np.var(d_arr, ddof=1))
    factor = (1.0 / K) + (float(n_val_fold) / max(float(n_train_fold), 1.0))
    return float(np.sqrt(max(factor * var_s, 0.0)))


def _score_inner_predictor(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    task: str,
    classes: np.ndarray | None,
    seed: int,
) -> float:
    """Fast regularized inner-CV scorer returning higher-is-better scalar metric."""
    if X_tr.shape[1] == 0:
        if task == "regression":
            pred = np.full(len(y_va), float(np.mean(y_tr)))
            return -float(root_mean_squared_error(y_va, pred))
        elif task == "binary":
            return 0.5
        else:
            assert classes is not None
            C = len(classes)
            probs = np.full((len(y_va), C), 1.0 / max(C, 1))
            return -float(log_loss(y_va, probs, labels=classes))

    if task == "regression":
        m = RidgeCV(alphas=RIDGE_ALPHAS)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_va)
        return -float(root_mean_squared_error(y_va, pred))

    elif task == "binary":
        if len(np.unique(y_va)) < 2 or len(np.unique(y_tr)) < 2:
            return 0.5
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = LogisticRegression(C=1.0, max_iter=300, random_state=seed)
            m.fit(X_tr, y_tr)
            p = m.predict_proba(X_va)[:, 1]
        return float(roc_auc_score(y_va, p))

    else:
        assert classes is not None
        C = len(classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        Y_oh = np.zeros((len(y_tr), C), dtype=np.float64)
        for i, yv in enumerate(y_tr):
            Y_oh[i, class_to_idx[yv]] = 1.0
        m = RidgeCV(alphas=RIDGE_ALPHAS)
        m.fit(X_tr, Y_oh)
        raw = np.clip(m.predict(X_va), 1e-4, 1.0)
        probs = raw / raw.sum(axis=1, keepdims=True)
        return -float(log_loss(y_va, probs, labels=classes))


def evaluate_nadeau_bengio_gate(
    X_tab_tr: np.ndarray | None,
    X_mm_tr: np.ndarray,
    y_tr: np.ndarray,
    task: str,
    groups_tr: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage 3 Nadeau-Bengio Inner-CV Lift Gate + small-N Empirical-Bayes shrinkage alpha_B.

    Passes iff mean(Delta) > lambda_gate * SE_NB(Delta), where lambda_gate = 1.0
    for N < 300 and 0.5 otherwise. When N < 500 and gate passes, computes
    Empirical-Bayes shrinkage alpha_B in (0, 1] to attenuate noisy multimodal columns.
    """
    n_tr = len(y_tr)
    if X_mm_tr.shape[1] == 0 or n_tr < 10:
        return {
            "passed": False,
            "alpha_B": 0.0,
            "mean_delta": 0.0,
            "se_nb": 0.0,
            "lambda_gate": 1.0 if n_tr < 300 else 0.5,
            "fold_deltas": [],
        }

    X_tab_s, _ = _prep_tabular_numeric(
        X_tab_tr if X_tab_tr is not None else np.zeros((n_tr, 0)),
        np.zeros((1, 0 if X_tab_tr is None else X_tab_tr.shape[1])),
    )
    X_mm_s, _ = _prep_tabular_numeric(X_mm_tr, np.zeros((1, X_mm_tr.shape[1])))
    X_joint_s = np.hstack([X_tab_s, X_mm_s]) if X_tab_s.shape[1] > 0 else X_mm_s

    y_a = np.asarray(y_tr)
    classes = np.unique(y_a) if task == "multiclass" else None
    splits = _make_cv_splitter(y_a, task=task, groups=groups_tr, n_splits=n_splits, seed=seed)

    deltas: list[float] = []
    n_tr_sizes: list[int] = []
    n_va_sizes: list[int] = []

    for f_idx, (tr_i, va_i) in enumerate(splits):
        s_tab = _score_inner_predictor(
            X_tab_s[tr_i], y_a[tr_i], X_tab_s[va_i], y_a[va_i], task=task, classes=classes, seed=seed + f_idx
        )
        s_joint = _score_inner_predictor(
            X_joint_s[tr_i], y_a[tr_i], X_joint_s[va_i], y_a[va_i], task=task, classes=classes, seed=seed + f_idx
        )
        deltas.append(s_joint - s_tab)
        n_tr_sizes.append(len(tr_i))
        n_va_sizes.append(len(va_i))

    d_arr = np.asarray(deltas, dtype=np.float64)
    mean_delta = float(np.mean(d_arr))
    se_nb = nadeau_bengio_corrected_se(d_arr, float(np.mean(n_tr_sizes)), float(np.mean(n_va_sizes)))
    lambda_gate = 1.0 if n_tr < 300 else 0.5
    passed = bool(mean_delta > lambda_gate * se_nb and mean_delta > 1e-6)

    if not passed:
        alpha_B = 0.0
    elif n_tr < 500:
        alpha_B = float(np.clip(mean_delta / (mean_delta + se_nb + 1e-12), 0.15, 1.0))
    else:
        alpha_B = 1.0

    return {
        "passed": passed,
        "alpha_B": round(alpha_B, 4),
        "mean_delta": round(mean_delta, 6),
        "se_nb": round(se_nb, 6),
        "lambda_gate": lambda_gate,
        "fold_deltas": [round(float(x), 6) for x in d_arr],
    }
