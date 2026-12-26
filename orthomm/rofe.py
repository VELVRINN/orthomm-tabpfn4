"""R2 mean-bias removal and RoFE (Random Orthogonal Feature Embedding) PCA.

Eliminates two geometric failure modes when feeding embeddings to TabPFN:
1. Anisotropy / cone effect in pretrained encoders (removed via single-direction
   R2 mean-bias subtraction fitted strictly on train, followed by L2 renorm).
2. Simplex collapse under TabPFN's per-column standardization: naive PCA packs
   signal into PC1..PC3 and noise into tail PCs, so column standardization
   explodes tail PCs (collapsing pairwise distance correlation toward 0 as k->N-1).
   Right-multiplying unwhitened PCA scores by a deterministic Haar orthogonal
   matrix R in O(k) equalizes variance across all k coordinates before TabPFN's
   column standardization, preserving Euclidean geometry.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ortho_group
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _l2_normalize_rows(E: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    E = np.asarray(E, dtype=np.float64)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    out = E / safe_norms
    # Keep originally zero rows strictly zero
    out = np.where(norms > eps, out, 0.0)
    return out


def _r2_remove_mean_bias(
    E_tr: np.ndarray,
    E_te: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit single-direction mean bias strictly on train, subtract, and L2-renormalize."""
    E_tr_n = _l2_normalize_rows(E_tr, eps=eps)
    E_te_n = _l2_normalize_rows(E_te, eps=eps)

    mu = E_tr_n.mean(axis=0)
    mu_norm = float(np.linalg.norm(mu))
    if mu_norm > eps:
        u = mu / mu_norm
        E_tr_c = E_tr_n - np.outer(E_tr_n @ u, u)
        E_te_c = E_te_n - np.outer(E_te_n @ u, u)
    else:
        u = np.zeros_like(mu)
        E_tr_c = E_tr_n
        E_te_c = E_te_n

    return _l2_normalize_rows(E_tr_c, eps=eps), _l2_normalize_rows(E_te_c, eps=eps), u


def fit_transform_rofe_pca(
    E_tr: np.ndarray,
    E_te: np.ndarray,
    k: int,
    scale_before_pca: bool = True,
    seed: int = 42,
    apply_r2: bool = True,
    apply_haar: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit R2 -> optional StandardScaler -> PCA(k) -> deterministic Haar O(k) rotation strictly on train."""
    E_tr = np.asarray(E_tr, dtype=np.float64)
    E_te = np.asarray(E_te, dtype=np.float64)
    n_tr, d = E_tr.shape
    n_te = E_te.shape[0]

    if k <= 0 or d == 0 or n_tr < 2:
        return np.zeros((n_tr, 0), dtype=np.float32), np.zeros((n_te, 0), dtype=np.float32)

    k_eff = min(int(k), d, n_tr - 1)
    if k_eff <= 0:
        return np.zeros((n_tr, 0), dtype=np.float32), np.zeros((n_te, 0), dtype=np.float32)

    if apply_r2:
        X_tr, X_te, _ = _r2_remove_mean_bias(E_tr, E_te)
    else:
        X_tr, X_te = E_tr.copy(), E_te.copy()

    if scale_before_pca:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

    pca = PCA(n_components=k_eff, svd_solver="full" if min(n_tr, d) <= 1024 else "randomized", random_state=seed)
    Z_tr = pca.fit_transform(X_tr)
    Z_te = pca.transform(X_te)

    if apply_haar and k_eff >= 2:
        rng = np.random.default_rng(seed)
        R = ortho_group.rvs(dim=k_eff, random_state=rng)
        Z_tr = Z_tr @ R
        Z_te = Z_te @ R

    Z_tr = np.nan_to_num(Z_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Z_te = np.nan_to_num(Z_te, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return Z_tr, Z_te
