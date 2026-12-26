"""Unified OrthoMMCompressor supporting ablation rungs L0, L2, L3a, L3b, L4, and L5."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from orthomm.budget_gate import (
    classify_text_column_regime,
    compute_adaptive_budget,
    detect_placeholder_cluster,
    evaluate_nadeau_bengio_gate,
)
from orthomm.neighborhood import compute_cross_modal_and_surface, fit_transform_loo_knn_and_density
from orthomm.rofe import fit_transform_rofe_pca
from orthomm.supervised import fit_transform_nested_supervised_block

VALID_MODES = ("L0", "L2", "L3a", "L3b", "L4", "L5")


def _clean_text_array(raw_texts: list[str] | np.ndarray) -> list[str]:
    out: list[str] = []
    for v in raw_texts:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append("")
        else:
            s = str(v).strip()
            out.append("" if s.lower() in ("nan", "none", "null") else s)
    return out


def _fit_transform_tfidf_svd(
    raw_texts_tr: list[str] | np.ndarray,
    raw_texts_te: list[str] | np.ndarray,
    n_components: int,
    use_char_ngrams: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    tr_txt = _clean_text_array(raw_texts_tr)
    te_txt = _clean_text_array(raw_texts_te)
    if n_components <= 0 or not any(tr_txt):
        return np.zeros((len(tr_txt), 0), dtype=np.float32), np.zeros((len(te_txt), 0), dtype=np.float32)

    if use_char_ngrams:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=20000, min_df=2)
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True)

    try:
        X_tr_tf = vec.fit_transform(tr_txt)
        X_te_tf = vec.transform(te_txt)
    except ValueError:
        return np.zeros((len(tr_txt), 0), dtype=np.float32), np.zeros((len(te_txt), 0), dtype=np.float32)

    k_eff = min(int(n_components), X_tr_tf.shape[1] - 1, X_tr_tf.shape[0] - 1)
    if k_eff <= 0:
        return np.zeros((len(tr_txt), 0), dtype=np.float32), np.zeros((len(te_txt), 0), dtype=np.float32)

    svd = TruncatedSVD(n_components=k_eff, random_state=seed)
    Z_tr = svd.fit_transform(X_tr_tf).astype(np.float32)
    Z_te = svd.transform(X_te_tf).astype(np.float32)
    return (
        np.nan_to_num(Z_tr, nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(Z_te, nan=0.0, posinf=0.0, neginf=0.0),
    )


class OrthoMMCompressor:
    """Universal leak-free multimodal feature compressor for TabPFN-4.

    Modes:
      - L0:  Drop-MM (structured tabular features only)
      - L2:  TF-IDF / char n-gram + TruncatedSVD (text baseline)
      - L3a: Naive 30-PCA (unrotated PCA on raw embeddings)
      - L3b: R2 + RoFE-PCA (adaptive budget k_total, unsupervised orthogonal geometry)
      - L4:  Full OrthoMM representation (Supervised OOF/FWL/Procrustes-LightTAR + LOO k-NN
             + Cross-Modal/Surface + R2+RoFE-PCA) bounded to <= k_total columns (no lift gate)
      - L5:  Full Adaptive OrthoMM (L4 + Stage 1 quality gates + Stage 2 Adaptive Budget Law
             + Stage 3 Nadeau-Bengio Inner-CV Lift Gate & small-N Empirical-Bayes shrinkage)
    """

    def __init__(
        self,
        mode: str = "L5",
        task: str = "binary",
        seed: int = 42,
        n_splits: int = 5,
        s_pls: int = 2,
        naive_pca_k: int = 30,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        if task not in ("binary", "multiclass", "regression"):
            raise ValueError(f"Unsupported task: {task!r}")
        self.mode = mode
        self.task = task
        self.seed = int(seed)
        self.n_splits = int(n_splits)
        self.s_pls = int(s_pls)
        self.naive_pca_k = int(naive_pca_k)

    def _concat_embeddings(
        self,
        E_img_tr: np.ndarray | None,
        E_img_te: np.ndarray | None,
        E_txt_tr: np.ndarray | None,
        E_txt_te: np.ndarray | None,
        n_tr: int,
        n_te: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        tr_parts: list[np.ndarray] = []
        te_parts: list[np.ndarray] = []
        if E_img_tr is not None and E_img_te is not None and np.asarray(E_img_tr).shape[1] > 0:
            tr_parts.append(np.asarray(E_img_tr, dtype=np.float64))
            te_parts.append(np.asarray(E_img_te, dtype=np.float64))
        if E_txt_tr is not None and E_txt_te is not None and np.asarray(E_txt_tr).shape[1] > 0:
            tr_parts.append(np.asarray(E_txt_tr, dtype=np.float64))
            te_parts.append(np.asarray(E_txt_te, dtype=np.float64))
        if not tr_parts:
            return np.zeros((n_tr, 0), dtype=np.float64), np.zeros((n_te, 0), dtype=np.float64)
        return np.hstack(tr_parts), np.hstack(te_parts)

    def fit_transform(
        self,
        X_tab_tr: np.ndarray | None,
        X_tab_te: np.ndarray | None,
        y_tr: np.ndarray,
        E_img_tr: np.ndarray | None = None,
        E_img_te: np.ndarray | None = None,
        E_txt_tr: np.ndarray | None = None,
        E_txt_te: np.ndarray | None = None,
        raw_texts_tr: list[str] | np.ndarray | None = None,
        raw_texts_te: list[str] | np.ndarray | None = None,
        groups_tr: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Fit strictly on train (y_tr only) and transform (X_tr, X_te)."""
        y_tr_a = np.asarray(y_tr)
        n_tr = len(y_tr_a)

        if X_tab_tr is not None and X_tab_te is not None:
            X_tab_tr_a = np.asarray(X_tab_tr, dtype=np.float32)
            X_tab_te_a = np.asarray(X_tab_te, dtype=np.float32)
            if X_tab_tr_a.ndim == 1:
                X_tab_tr_a = X_tab_tr_a.reshape(-1, 1)
                X_tab_te_a = X_tab_te_a.reshape(-1, 1)
            n_te = X_tab_te_a.shape[0]
            p_tab = X_tab_tr_a.shape[1]
        else:
            if E_img_te is not None:
                n_te = len(E_img_te)
            elif E_txt_te is not None:
                n_te = len(E_txt_te)
            elif raw_texts_te is not None:
                n_te = len(raw_texts_te)
            else:
                raise ValueError("Cannot infer n_te without X_tab_te or any multimodal test array.")
            p_tab = 0
            X_tab_tr_a = np.zeros((n_tr, 0), dtype=np.float32)
            X_tab_te_a = np.zeros((n_te, 0), dtype=np.float32)

        n_classes = int(len(np.unique(y_tr_a))) if self.task != "regression" else 1
        budget = compute_adaptive_budget(n_train=n_tr, p_tab=p_tab, task=self.task, n_classes=n_classes)

        report: dict[str, Any] = {
            "mode": self.mode,
            "task": self.task,
            "n_train": n_tr,
            "n_test": n_te,
            "p_tab": p_tab,
            "n_classes": n_classes,
            "budget": budget,
            "stage1": {},
            "stage3_gate": None,
            "n_mm_cols": 0,
        }

        if self.mode == "L0":
            return X_tab_tr_a, X_tab_te_a, report

        E_tr, E_te = self._concat_embeddings(E_img_tr, E_img_te, E_txt_tr, E_txt_te, n_tr, n_te)

        # Stage 1 pre-extraction checks
        text_regime = classify_text_column_regime(raw_texts_tr) if raw_texts_tr is not None else None
        ph_info = detect_placeholder_cluster(E_tr, seed=self.seed) if E_tr.shape[1] > 0 else {
            "placeholder_frac": 0.0,
            "is_placeholder_dominated": False,
        }
        report["stage1"] = {"text_regime": text_regime, "placeholder": ph_info}

        if self.mode == "L2":
            use_char = bool(text_regime and text_regime["recommend_char_ngram"])
            mm_tr, mm_te = (
                _fit_transform_tfidf_svd(raw_texts_tr, raw_texts_te, n_components=budget["k_total"], use_char_ngrams=use_char, seed=self.seed)
                if raw_texts_tr is not None and raw_texts_te is not None
                else (np.zeros((n_tr, 0), dtype=np.float32), np.zeros((n_te, 0), dtype=np.float32))
            )

        elif self.mode == "L3a":
            mm_tr, mm_te = fit_transform_rofe_pca(
                E_tr, E_te, k=self.naive_pca_k, scale_before_pca=False, seed=self.seed, apply_r2=False, apply_haar=False
            )

        elif self.mode == "L3b":
            mm_tr, mm_te = fit_transform_rofe_pca(
                E_tr, E_te, k=budget["k_total"], scale_before_pca=True, seed=self.seed, apply_r2=True, apply_haar=True
            )

        else:
            # L4 and L5: full OrthoMM budgeted to <= k_total
            k_total = budget["k_total"]
            core_tr_list: list[np.ndarray] = []
            core_te_list: list[np.ndarray] = []

            if E_tr.shape[1] > 0:
                sup_tr, sup_te, sup_diag = fit_transform_nested_supervised_block(
                    X_tab_tr=X_tab_tr_a,
                    X_tab_te=X_tab_te_a,
                    E_tr=E_tr,
                    E_te=E_te,
                    y_tr=y_tr_a,
                    task=self.task,
                    groups_tr=groups_tr,
                    n_splits=self.n_splits,
                    s_pls=self.s_pls,
                    seed=self.seed,
                    apply_r2=True,
                    return_diagnostics=True,
                )
                report["supervised_diag"] = {
                    "kappa_direct": sup_diag["kappa_direct"],
                    "kappa_fwl": sup_diag["kappa_fwl"],
                    "kappa_pls": sup_diag["kappa_pls"],
                }
                knn_tr, knn_te, knn_diag = fit_transform_loo_knn_and_density(
                    E_tr=E_tr,
                    y_tr=y_tr_a,
                    E_te=E_te,
                    task=self.task,
                    groups_tr=groups_tr,
                    k_list=(5, 25),
                    apply_r2=True,
                )
                report["knn_diag"] = knn_diag
                core_tr_list.extend([sup_tr, knn_tr])
                core_te_list.extend([sup_te, knn_te])

            surf_tr, surf_te = compute_cross_modal_and_surface(
                E_img_vlm_tr=E_img_tr,
                E_txt_vlm_tr=E_txt_tr,
                E_img_vlm_te=E_img_te,
                E_txt_vlm_te=E_txt_te,
                raw_texts_tr=raw_texts_tr,
                raw_texts_te=raw_texts_te,
                n_tr=n_tr,
                n_te=n_te,
            )
            if surf_tr.shape[1] > 0:
                core_tr_list.append(surf_tr)
                core_te_list.append(surf_te)

            # If Stage 1 detects dirty-category text and no dense embeddings exist, use char n-gram SVD
            if E_tr.shape[1] == 0 and raw_texts_tr is not None and raw_texts_te is not None:
                use_char = bool(text_regime and text_regime["recommend_char_ngram"])
                tf_tr, tf_te = _fit_transform_tfidf_svd(
                    raw_texts_tr, raw_texts_te, n_components=k_total, use_char_ngrams=use_char, seed=self.seed
                )
                core_tr_list.append(tf_tr)
                core_te_list.append(tf_te)

            core_tr_raw = np.hstack(core_tr_list) if core_tr_list else np.zeros((n_tr, 0), dtype=np.float32)
            core_te_raw = np.hstack(core_te_list) if core_te_list else np.zeros((n_te, 0), dtype=np.float32)

            # Budget core cleanly to <= k_core while keeping top supervised + k-NN columns verbatim
            k_core_lim = budget["k_core"]
            if core_tr_raw.shape[1] > k_core_lim:
                # Keep priority leading columns (direct, fwl, pls, knn) up to k_core_lim - 2 and compress tail with RoFE-2
                n_keep = max(1, k_core_lim - 2)
                tail_k = k_core_lim - n_keep
                tail_tr, tail_te = fit_transform_rofe_pca(
                    core_tr_raw[:, n_keep:],
                    core_te_raw[:, n_keep:],
                    k=tail_k,
                    scale_before_pca=True,
                    seed=self.seed + 31,
                    apply_r2=False,
                    apply_haar=True,
                )
                core_tr = np.hstack([core_tr_raw[:, :n_keep], tail_tr])
                core_te = np.hstack([core_te_raw[:, :n_keep], tail_te])
            else:
                core_tr, core_te = core_tr_raw, core_te_raw

            k_rofe_rem = max(0, k_total - core_tr.shape[1])
            if E_tr.shape[1] > 0 and k_rofe_rem > 0 and not ph_info["is_placeholder_dominated"]:
                rofe_tr, rofe_te = fit_transform_rofe_pca(
                    E_tr, E_te, k=k_rofe_rem, scale_before_pca=True, seed=self.seed, apply_r2=True, apply_haar=True
                )
                mm_tr = np.hstack([core_tr, rofe_tr])
                mm_te = np.hstack([core_te, rofe_te])
            else:
                mm_tr, mm_te = core_tr, core_te

            # Stage 3 Nadeau-Bengio Lift Gate & small-N Empirical-Bayes shrinkage (L5 only)
            if self.mode == "L5" and mm_tr.shape[1] > 0:
                gate = evaluate_nadeau_bengio_gate(
                    X_tab_tr=X_tab_tr_a,
                    X_mm_tr=mm_tr,
                    y_tr=y_tr_a,
                    task=self.task,
                    groups_tr=groups_tr,
                    n_splits=self.n_splits,
                    seed=self.seed,
                )
                report["stage3_gate"] = gate
                if not gate["passed"]:
                    mm_tr = np.zeros((n_tr, 0), dtype=np.float32)
                    mm_te = np.zeros((n_te, 0), dtype=np.float32)
                elif gate["alpha_B"] < 1.0:
                    alpha = np.float32(gate["alpha_B"])
                    mm_tr = mm_tr * alpha
                    mm_te = mm_te * alpha

        mm_tr = np.nan_to_num(mm_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        mm_te = np.nan_to_num(mm_te, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        report["n_mm_cols"] = int(mm_tr.shape[1])

        X_tr_out = np.hstack([X_tab_tr_a, mm_tr]) if mm_tr.shape[1] > 0 else X_tab_tr_a
        X_te_out = np.hstack([X_tab_te_a, mm_te]) if mm_te.shape[1] > 0 else X_tab_te_a
        X_tr_out = np.nan_to_num(X_tr_out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X_te_out = np.nan_to_num(X_te_out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return X_tr_out, X_te_out, report
