"""Nonparametric group-masked LOO Cosine k-NN, density/placeholder detectors, LOO centroid margin, and cross-modal/surface signals."""

from __future__ import annotations

import numpy as np

from orthomm.rofe import _l2_normalize_rows, _r2_remove_mean_bias


def _softmax_rows(logits: np.ndarray, tau: float = 0.07) -> np.ndarray:
    scaled = logits / max(float(tau), 1e-4)
    row_max = np.max(scaled, axis=1, keepdims=True)
    # Handle all -inf rows cleanly
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    ex = np.exp(np.clip(scaled - row_max, -60.0, 0.0))
    ex = np.where(np.isfinite(logits), ex, 0.0)
    denom = ex.sum(axis=1, keepdims=True)
    return np.where(denom > 1e-12, ex / np.where(denom > 1e-12, denom, 1.0), 0.0)


def _topk_values_and_indices(S: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n_rows, n_cols = S.shape
    k_eff = max(1, min(int(k), n_cols))
    if k_eff == n_cols:
        idx = np.argsort(-S, axis=1)
    else:
        part = np.argpartition(-S, kth=k_eff - 1, axis=1)[:, :k_eff]
        row_arange = np.arange(n_rows)[:, None]
        part_vals = S[row_arange, part]
        order = np.argsort(-part_vals, axis=1)
        idx = part[row_arange, order]
    row_arange = np.arange(n_rows)[:, None]
    vals = S[row_arange, idx]
    return vals, idx


def _compute_loo_centroid_margin(
    E_tr_u: np.ndarray,
    y_tr: np.ndarray,
    E_te_u: np.ndarray,
    task: str,
    groups_tr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-cost leave-one-out / leave-one-group-out class-centroid margin."""
    n_tr, d = E_tr_u.shape
    n_te = E_te_u.shape[0]
    eps = 1e-12

    if task == "regression":
        # Continuous target-weighted direction margin (top-half vs bottom-half LOO)
        y_med = float(np.median(y_tr))
        y_bin = (y_tr >= y_med).astype(np.int64)
        return _compute_loo_centroid_margin(E_tr_u, y_bin, E_te_u, task="binary", groups_tr=groups_tr)

    classes = np.unique(y_tr)
    C = len(classes)
    if C < 2:
        return np.zeros((n_tr, 1), dtype=np.float64), np.zeros((n_te, 1), dtype=np.float64)

    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[v] for v in y_tr], dtype=np.int64)

    # Full class sums and counts
    sums = np.zeros((C, d), dtype=np.float64)
    counts = np.zeros(C, dtype=np.float64)
    for c_i in range(C):
        mask = y_idx == c_i
        sums[c_i] = E_tr_u[mask].sum(axis=0)
        counts[c_i] = float(mask.sum())

    # Full normalized centroids for test
    centroids_full = sums / np.maximum(counts[:, None], 1.0)
    centroids_full = _l2_normalize_rows(centroids_full, eps=eps)

    if task == "binary" or C == 2:
        # Margin = sim(x, c_1) - sim(x, c_0)
        te_margin = (E_te_u @ centroids_full[1]) - (E_te_u @ centroids_full[0])

        tr_margin = np.zeros(n_tr, dtype=np.float64)
        if groups_tr is None:
            for i in range(n_tr):
                c_own = y_idx[i]
                # Subtract sample i strictly from its own class sum
                s0 = sums[0] - (E_tr_u[i] if c_own == 0 else 0.0)
                n0 = max(counts[0] - (1.0 if c_own == 0 else 0.0), 1.0)
                s1 = sums[1] - (E_tr_u[i] if c_own == 1 else 0.0)
                n1 = max(counts[1] - (1.0 if c_own == 1 else 0.0), 1.0)
                c0 = s0 / (np.linalg.norm(s0) + eps) if n0 > 0 else np.zeros(d)
                c1 = s1 / (np.linalg.norm(s1) + eps) if n1 > 0 else np.zeros(d)
                tr_margin[i] = float(np.dot(E_tr_u[i], c1) - np.dot(E_tr_u[i], c0))
        else:
            for g in np.unique(groups_tr):
                g_mask = groups_tr == g
                g_e0 = E_tr_u[g_mask & (y_idx == 0)]
                g_e1 = E_tr_u[g_mask & (y_idx == 1)]
                s0 = sums[0] - g_e0.sum(axis=0)
                s1 = sums[1] - g_e1.sum(axis=0)
                c0 = s0 / (np.linalg.norm(s0) + eps)
                c1 = s1 / (np.linalg.norm(s1) + eps)
                tr_margin[g_mask] = (E_tr_u[g_mask] @ c1) - (E_tr_u[g_mask] @ c0)
        return tr_margin.reshape(-1, 1), te_margin.reshape(-1, 1)

    else:
        # Multiclass: top1 - top2 centroid similarity margin + max centroid similarity
        sim_te = E_te_u @ centroids_full.T  # (n_te, C)
        top2_te = np.sort(sim_te, axis=1)[:, -2:]
        te_margin = (top2_te[:, 1] - top2_te[:, 0]).reshape(-1, 1)

        tr_margin = np.zeros((n_tr, 1), dtype=np.float64)
        if groups_tr is None:
            # Vectorized exact LOO: only class y_idx[i] centroid changes for row i
            sim_tr = E_tr_u @ centroids_full.T
            for i in range(n_tr):
                c_own = y_idx[i]
                s_own = sums[c_own] - E_tr_u[i]
                c_own_norm = s_own / (np.linalg.norm(s_own) + eps)
                row_sims = sim_tr[i].copy()
                row_sims[c_own] = float(np.dot(E_tr_u[i], c_own_norm))
                t2 = np.partition(row_sims, -2)[-2:]
                tr_margin[i, 0] = float(max(t2) - min(t2))
        else:
            for g in np.unique(groups_tr):
                g_mask = groups_tr == g
                sums_g = sums.copy()
                for c_i in range(C):
                    gm_c = g_mask & (y_idx == c_i)
                    if gm_c.any():
                        sums_g[c_i] -= E_tr_u[gm_c].sum(axis=0)
                cent_g = _l2_normalize_rows(sums_g, eps=eps)
                sg = E_tr_u[g_mask] @ cent_g.T
                t2 = np.sort(sg, axis=1)[:, -2:]
                tr_margin[g_mask, 0] = t2[:, 1] - t2[:, 0]
        return tr_margin, te_margin


def fit_transform_loo_knn_and_density(
    E_tr: np.ndarray,
    y_tr: np.ndarray,
    E_te: np.ndarray,
    task: str = "binary",
    groups_tr: np.ndarray | None = None,
    k_list: tuple[int, ...] = (5, 25),
    tau: float = 0.07,
    m_prior: float = 5.0,
    apply_r2: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Group-masked LOO cosine k-NN target stats, density, placeholder detector, and LOO centroid margin.

    Masks self (diag = -inf) AND all same-group rows (groups_tr[i] == groups_tr[j] -> -inf)
    on train so entity leakage is mathematically impossible.
    """
    E_tr_a = np.asarray(E_tr, dtype=np.float64)
    E_te_a = np.asarray(E_te, dtype=np.float64)
    y_tr_a = np.asarray(y_tr)
    n_tr, d = E_tr_a.shape
    n_te = E_te_a.shape[0]

    if d == 0 or n_tr < 3:
        return (
            np.zeros((n_tr, 0), dtype=np.float32),
            np.zeros((n_te, 0), dtype=np.float32),
            {"placeholder_frac_tr": 0.0, "placeholder_frac_te": 0.0},
        )

    if apply_r2:
        E_tr_u, E_te_u, _ = _r2_remove_mean_bias(E_tr_a, E_te_a)
    else:
        E_tr_u = _l2_normalize_rows(E_tr_a)
        E_te_u = _l2_normalize_rows(E_te_a)

    # Cosine similarity matrices (chunked if n_tr large to keep MacBook/Kaggle RAM tiny)
    # For n_tr <= 12000, float32 similarity fits cleanly in ~550 MB; chunk rows for safety.
    k_max = max(max(k_list), 1)
    k_max = min(k_max, max(1, n_tr - 1))

    def _query_topk(Q: np.ndarray, is_train: bool) -> tuple[np.ndarray, np.ndarray]:
        n_q = Q.shape[0]
        all_vals = np.empty((n_q, k_max), dtype=np.float64)
        all_idx = np.empty((n_q, k_max), dtype=np.int64)
        chunk = 1024
        E_tr_32 = E_tr_u.astype(np.float32)
        Q_32 = Q.astype(np.float32)
        for start in range(0, n_q, chunk):
            end = min(start + chunk, n_q)
            S = (Q_32[start:end] @ E_tr_32.T).astype(np.float64)
            if is_train:
                rows = np.arange(end - start)
                cols = np.arange(start, end)
                S[rows, cols] = -np.inf
                if groups_tr is not None:
                    g_chunk = groups_tr[start:end]
                    same_g = g_chunk[:, None] == groups_tr[None, :]
                    S[same_g] = -np.inf
            vals, idx = _topk_values_and_indices(S, k_max)
            all_vals[start:end] = vals
            all_idx[start:end] = idx
        return all_vals, all_idx

    tr_vals, tr_idx = _query_topk(E_tr_u, is_train=True)
    te_vals, te_idx = _query_topk(E_te_u, is_train=False)

    tr_feats: list[np.ndarray] = []
    te_feats: list[np.ndarray] = []

    if task in ("regression", "binary"):
        y_num = y_tr_a.astype(np.float64)
        y_prior = float(np.mean(y_num))
        for k in k_list:
            ke = min(int(k), k_max)
            w_tr = _softmax_rows(tr_vals[:, :ke], tau=tau)
            w_te = _softmax_rows(te_vals[:, :ke], tau=tau)
            # Effective neighbor count for Empirical-Bayes shrinkage
            n_eff_tr = np.sum(np.isfinite(tr_vals[:, :ke]), axis=1)
            n_eff_te = np.sum(np.isfinite(te_vals[:, :ke]), axis=1)
            raw_tr = np.sum(w_tr * y_num[tr_idx[:, :ke]], axis=1)
            raw_te = np.sum(w_te * y_num[te_idx[:, :ke]], axis=1)
            eb_tr = (n_eff_tr * raw_tr + m_prior * y_prior) / (n_eff_tr + m_prior)
            eb_te = (n_eff_te * raw_te + m_prior * y_prior) / (n_eff_te + m_prior)
            tr_feats.append(eb_tr.reshape(-1, 1))
            te_feats.append(eb_te.reshape(-1, 1))
    else:
        # Multiclass: top-class posterior probability, top1-top2 margin, and neighbor class entropy
        classes = np.unique(y_tr_a)
        C = len(classes)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([class_to_idx[v] for v in y_tr_a], dtype=np.int64)
        priors = np.bincount(y_idx, minlength=C).astype(np.float64) / max(n_tr, 1)

        for k in k_list:
            ke = min(int(k), k_max)
            for is_tr, vals, idx, store in (
                (True, tr_vals[:, :ke], tr_idx[:, :ke], tr_feats),
                (False, te_vals[:, :ke], te_idx[:, :ke], te_feats),
            ):
                w = _softmax_rows(vals, tau=tau)
                n_q = vals.shape[0]
                n_eff = np.sum(np.isfinite(vals), axis=1, keepdims=True)
                # Accumulate weighted class votes sparsely per query row
                probs = np.zeros((n_q, C), dtype=np.float64)
                nbr_cls = y_idx[idx]
                for j in range(ke):
                    np.add.at(probs, (np.arange(n_q), nbr_cls[:, j]), w[:, j])
                eb = (n_eff * probs + m_prior * priors[None, :]) / (n_eff + m_prior)
                top2 = np.sort(eb, axis=1)[:, -2:] if C >= 2 else np.hstack([np.zeros((n_q, 1)), eb])
                top1_p = top2[:, 1:2]
                margin_p = top2[:, 1:2] - top2[:, 0:1]
                ent = -np.sum(eb * np.log(np.clip(eb, 1e-12, 1.0)), axis=1, keepdims=True) / max(np.log(C), 1.0)
                if k == k_list[0]:
                    store.extend([top1_p, margin_p, ent])
                else:
                    store.append(top1_p)

    # Local density (mean_sim over top-k_max) & placeholder detector (s_max > 0.995)
    tr_finite = np.where(np.isfinite(tr_vals), tr_vals, 0.0)
    te_finite = np.where(np.isfinite(te_vals), te_vals, 0.0)
    mean_sim_tr = tr_finite.mean(axis=1, keepdims=True)
    mean_sim_te = te_finite.mean(axis=1, keepdims=True)
    s_max_tr = tr_finite[:, 0:1]
    s_max_te = te_finite[:, 0:1]
    is_ph_tr = (s_max_tr > 0.995).astype(np.float64)
    is_ph_te = (s_max_te > 0.995).astype(np.float64)

    # Exact zero-cost LOO class-centroid margin
    cent_tr, cent_te = _compute_loo_centroid_margin(E_tr_u, y_tr_a, E_te_u, task=task, groups_tr=groups_tr)

    tr_feats.extend([mean_sim_tr, s_max_tr, is_ph_tr, cent_tr])
    te_feats.extend([mean_sim_te, s_max_te, is_ph_te, cent_te])

    out_tr = np.nan_to_num(np.hstack(tr_feats), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out_te = np.nan_to_num(np.hstack(te_feats), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    diag = {
        "placeholder_frac_tr": float(is_ph_tr.mean()),
        "placeholder_frac_te": float(is_ph_te.mean()),
        "mean_sim_tr": float(mean_sim_tr.mean()),
    }
    return out_tr, out_te, diag


def _embedding_entropy(E: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Coordinate energy Shannon entropy (normalized to [0, 1]) of each embedding vector."""
    E_a = np.asarray(E, dtype=np.float64)
    sq = E_a * E_a
    denom = sq.sum(axis=1, keepdims=True)
    p = np.where(denom > eps, sq / np.where(denom > eps, denom, 1.0), 1.0 / max(E_a.shape[1], 1))
    ent = -np.sum(p * np.log(np.clip(p, eps, 1.0)), axis=1, keepdims=True)
    return ent / max(np.log(max(E_a.shape[1], 2)), 1.0)


def _text_surface_stats(texts: list[str] | np.ndarray) -> np.ndarray:
    """Lightweight text surface statistics: log1p(chars), log1p(words), digit ratio, upper ratio, has_text."""
    n = len(texts)
    out = np.zeros((n, 5), dtype=np.float64)
    for i, val in enumerate(texts):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        s = str(val).strip()
        if not s or s.lower() in ("nan", "none", "null"):
            continue
        n_ch = len(s)
        n_wd = len(s.split())
        n_dig = sum(ch.isdigit() for ch in s)
        n_up = sum(ch.isupper() for ch in s)
        out[i, 0] = np.log1p(n_ch)
        out[i, 1] = np.log1p(n_wd)
        out[i, 2] = n_dig / max(n_ch, 1)
        out[i, 3] = n_up / max(n_ch, 1)
        out[i, 4] = 1.0
    return out


def compute_cross_modal_and_surface(
    E_img_vlm_tr: np.ndarray | None = None,
    E_txt_vlm_tr: np.ndarray | None = None,
    E_img_vlm_te: np.ndarray | None = None,
    E_txt_vlm_te: np.ndarray | None = None,
    raw_texts_tr: list[str] | np.ndarray | None = None,
    raw_texts_te: list[str] | np.ndarray | None = None,
    n_tr: int | None = None,
    n_te: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-modal alignment z_align, pre-norm L2 norm, coordinate entropy, missingness flags & text surface stats."""
    if n_tr is None:
        if E_img_vlm_tr is not None:
            n_tr = len(E_img_vlm_tr)
        elif E_txt_vlm_tr is not None:
            n_tr = len(E_txt_vlm_tr)
        elif raw_texts_tr is not None:
            n_tr = len(raw_texts_tr)
        else:
            raise ValueError("Cannot infer n_tr when all inputs are None.")
    if n_te is None:
        if E_img_vlm_te is not None:
            n_te = len(E_img_vlm_te)
        elif E_txt_vlm_te is not None:
            n_te = len(E_txt_vlm_te)
        elif raw_texts_te is not None:
            n_te = len(raw_texts_te)
        else:
            raise ValueError("Cannot infer n_te when all inputs are None.")

    tr_blocks: list[np.ndarray] = []
    te_blocks: list[np.ndarray] = []

    if E_img_vlm_tr is not None and E_img_vlm_te is not None and E_img_vlm_tr.shape[1] > 0:
        img_norm_tr = np.linalg.norm(E_img_vlm_tr, axis=1, keepdims=True)
        img_norm_te = np.linalg.norm(E_img_vlm_te, axis=1, keepdims=True)
        has_img_tr = (img_norm_tr > 1e-8).astype(np.float64)
        has_img_te = (img_norm_te > 1e-8).astype(np.float64)
        img_ent_tr = _embedding_entropy(E_img_vlm_tr)
        img_ent_te = _embedding_entropy(E_img_vlm_te)
        tr_blocks.extend([img_norm_tr, img_ent_tr, has_img_tr])
        te_blocks.extend([img_norm_te, img_ent_te, has_img_te])

    if E_txt_vlm_tr is not None and E_txt_vlm_te is not None and E_txt_vlm_tr.shape[1] > 0:
        txt_norm_tr = np.linalg.norm(E_txt_vlm_tr, axis=1, keepdims=True)
        txt_norm_te = np.linalg.norm(E_txt_vlm_te, axis=1, keepdims=True)
        has_txt_tr = (txt_norm_tr > 1e-8).astype(np.float64)
        has_txt_te = (txt_norm_te > 1e-8).astype(np.float64)
        txt_ent_tr = _embedding_entropy(E_txt_vlm_tr)
        txt_ent_te = _embedding_entropy(E_txt_vlm_te)
        tr_blocks.extend([txt_norm_tr, txt_ent_tr, has_txt_tr])
        te_blocks.extend([txt_norm_te, txt_ent_te, has_txt_te])

    # Shared-space SigLIP/CLIP cross-modal alignment z_align (standardized strictly on train)
    if (
        E_img_vlm_tr is not None
        and E_txt_vlm_tr is not None
        and E_img_vlm_te is not None
        and E_txt_vlm_te is not None
        and E_img_vlm_tr.shape[1] == E_txt_vlm_tr.shape[1]
        and E_img_vlm_tr.shape[1] > 0
    ):
        ui_tr = _l2_normalize_rows(E_img_vlm_tr)
        ut_tr = _l2_normalize_rows(E_txt_vlm_tr)
        ui_te = _l2_normalize_rows(E_img_vlm_te)
        ut_te = _l2_normalize_rows(E_txt_vlm_te)
        cos_tr = np.sum(ui_tr * ut_tr, axis=1, keepdims=True)
        cos_te = np.sum(ui_te * ut_te, axis=1, keepdims=True)
        mu_c = float(cos_tr.mean())
        sd_c = float(cos_tr.std()) + 1e-8
        tr_blocks.append((cos_tr - mu_c) / sd_c)
        te_blocks.append((cos_te - mu_c) / sd_c)

    if raw_texts_tr is not None and raw_texts_te is not None:
        tr_blocks.append(_text_surface_stats(raw_texts_tr))
        te_blocks.append(_text_surface_stats(raw_texts_te))

    if not tr_blocks:
        return np.zeros((n_tr, 0), dtype=np.float32), np.zeros((n_te, 0), dtype=np.float32)

    out_tr = np.nan_to_num(np.hstack(tr_blocks), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out_te = np.nan_to_num(np.hstack(te_blocks), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out_tr, out_te
