"""Stage 1A Cloud GPU Runner: Full 7-Rung TabPFN-3.5-Fast Ablation across MulTaBench Core-40 (x3 folds)
+ Compact Stage 1C Feature Bundle Export (Core-40 + STRABLE-12 with BGE-small).

Zero hosted TabPFN-4 API credits consumed (runs local TabPFN-3.5-Fast on Colab T4 GPU).
Checkpoints every single dataset immediately so work is never lost on timeout.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import log_loss, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.preprocessing import OrdinalEncoder

os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import multabench
import strable
from multabench import Size
from multabench.benchmark.metrics import score as mb_score
from multabench.datasets.objects import SupervisedTask
from skrub import StringEncoder
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion

from orthomm.budget_gate import (
    classify_text_column_regime,
    compute_adaptive_budget,
    detect_placeholder_cluster,
    evaluate_nadeau_bengio_gate,
)
from orthomm.neighborhood import compute_cross_modal_and_surface, fit_transform_loo_knn_and_density
from orthomm.rofe import fit_transform_rofe_pca
from orthomm.supervised import fit_transform_nested_supervised_block

WORK_DIR = Path(os.environ.get("STAGE1A_WORK_DIR", "/content/stage1a_work"))
OUT_DIR = WORK_DIR / "out"
PER_DS_DIR = OUT_DIR / "per_dataset"
BUNDLE_DIR = OUT_DIR / "stage1c_bundles"
STRABLE_BUNDLE_DIR = BUNDLE_DIR / "strable12"
CORE40_BUNDLE_DIR = BUNDLE_DIR / "core40"
SEED = 42


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _extract_struct_and_text_cols(
    x_tr: pd.DataFrame,
    x_te: pd.DataFrame,
    image_col: str | None,
    text_cols_from_emb: list[str] | None,
    modality: str,
) -> tuple[list[str], list[str]]:
    """Separate structured tabular columns from raw text and image columns cleanly."""
    img_set = {image_col} if image_col else set()
    if text_cols_from_emb:
        text_cols = [c for c in text_cols_from_emb if c in x_tr.columns and c not in img_set]
    elif modality in ("text", "image-text"):
        text_cols = []
        for c in x_tr.columns:
            if c in img_set:
                continue
            dt = x_tr[c].dtype
            if pd.api.types.is_string_dtype(dt) or dt == object:
                # Distinguish free text from categorical
                if not isinstance(dt, pd.CategoricalDtype):
                    text_cols.append(c)
    else:
        text_cols = []

    text_set = set(text_cols)
    struct_cols = [c for c in x_tr.columns if c not in img_set and c not in text_set]
    return struct_cols, text_cols


def _prep_tab_frames(
    x_tr: pd.DataFrame,
    x_te: pd.DataFrame,
    struct_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """Return (df_tab_tr, df_tab_te) for TabPFN + numeric (X_num_tr, X_num_te) for FWL residualizer."""
    if not struct_cols:
        df_tr = pd.DataFrame({"_const_0": np.zeros(len(x_tr), dtype=np.float32)})
        df_te = pd.DataFrame({"_const_0": np.zeros(len(x_te), dtype=np.float32)})
        return df_tr, df_te, np.zeros((len(x_tr), 0), dtype=np.float32), np.zeros((len(x_te), 0), dtype=np.float32), []

    df_tr = x_tr[struct_cols].reset_index(drop=True).copy()
    df_te = x_te[struct_cols].reset_index(drop=True).copy()
    cat_cols: list[str] = []
    num_blocks_tr: list[np.ndarray] = []
    num_blocks_te: list[np.ndarray] = []

    for c in struct_cols:
        s_tr = df_tr[c]
        s_te = df_te[c]
        if pd.api.types.is_datetime64_any_dtype(s_tr):
            v_tr = s_tr.astype("int64").astype(np.float64).to_numpy() / 1e9
            v_te = s_te.astype("int64").astype(np.float64).to_numpy() / 1e9
            v_tr = np.where(s_tr.isna(), np.nan, v_tr).astype(np.float32)
            v_te = np.where(s_te.isna(), np.nan, v_te).astype(np.float32)
            df_tr[c] = v_tr
            df_te[c] = v_te
            num_blocks_tr.append(v_tr.reshape(-1, 1))
            num_blocks_te.append(v_te.reshape(-1, 1))
        elif pd.api.types.is_numeric_dtype(s_tr) and not pd.api.types.is_bool_dtype(s_tr):
            v_tr = pd.to_numeric(s_tr, errors="coerce").to_numpy(dtype=np.float32)
            v_te = pd.to_numeric(s_te, errors="coerce").to_numpy(dtype=np.float32)
            df_tr[c] = v_tr
            df_te[c] = v_te
            num_blocks_tr.append(v_tr.reshape(-1, 1))
            num_blocks_te.append(v_te.reshape(-1, 1))
        else:
            # Categorical / boolean / string-coded struct column
            cat_cols.append(c)
            tr_str = s_tr.astype("object").where(s_tr.notna(), "__NA__").astype(str)
            te_str = s_te.astype("object").where(s_te.notna(), "__NA__").astype(str)
            cats = pd.Index(tr_str.unique())
            df_tr[c] = pd.Categorical(tr_str, categories=cats)
            df_te[c] = pd.Categorical(te_str, categories=cats)
            # Frequency + ordinal numeric representation strictly from train for FWL
            freq = tr_str.value_counts(normalize=True)
            f_tr = tr_str.map(freq).fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
            f_te = te_str.map(freq).fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
            oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            o_tr = oe.fit_transform(tr_str.to_numpy().reshape(-1, 1)).astype(np.float32)
            o_te = oe.transform(te_str.to_numpy().reshape(-1, 1)).astype(np.float32)
            num_blocks_tr.append(np.hstack([f_tr, o_tr]))
            num_blocks_te.append(np.hstack([f_te, o_te]))

    X_num_tr = np.hstack(num_blocks_tr).astype(np.float32) if num_blocks_tr else np.zeros((len(x_tr), 0), dtype=np.float32)
    X_num_te = np.hstack(num_blocks_te).astype(np.float32) if num_blocks_te else np.zeros((len(x_te), 0), dtype=np.float32)
    return df_tr, df_te, X_num_tr, X_num_te, cat_cols


def _append_mm_df(df_tab: pd.DataFrame, mm_arr: np.ndarray, prefix: str) -> pd.DataFrame:
    if mm_arr is None or mm_arr.shape[1] == 0:
        return df_tab.copy()
    mm_cols = {f"{prefix}_{i}": mm_arr[:, i].astype(np.float32) for i in range(mm_arr.shape[1])}
    # Drop dummy _const_0 column if real multimodal features are added
    base = df_tab.drop(columns=["_const_0"], errors="ignore").reset_index(drop=True)
    return pd.concat([base, pd.DataFrame(mm_cols)], axis=1)


def _append_native_text_df(df_base: pd.DataFrame, x_raw: pd.DataFrame, text_cols: list[str]) -> pd.DataFrame:
    base = df_base.drop(columns=["_const_0"], errors="ignore").reset_index(drop=True)
    if not text_cols:
        return base
    txt_part = pd.DataFrame(
        {
            c: x_raw[c].reset_index(drop=True).astype("object").where(x_raw[c].reset_index(drop=True).notna(), "").astype("string")
            for c in text_cols
        }
    )
    return pd.concat([base, txt_part], axis=1)


def _fit_skrub_string_encoder(
    x_tr: pd.DataFrame,
    x_te: pd.DataFrame,
    text_cols: list[str],
    n_components: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    if not text_cols:
        return np.zeros((len(x_tr), 0), dtype=np.float32), np.zeros((len(x_te), 0), dtype=np.float32)
    # If >4 text columns, concatenate into 1 bounded string column for fast lexical SVD
    if len(text_cols) > 4:
        tr_series_list = [x_tr[text_cols].fillna("").astype(str).agg(" | ".join, axis=1).str.slice(0, 512).reset_index(drop=True)]
        te_series_list = [x_te[text_cols].fillna("").astype(str).agg(" | ".join, axis=1).str.slice(0, 512).reset_index(drop=True)]
    else:
        tr_series_list = [x_tr[c].fillna("").astype(str).str.slice(0, 512).reset_index(drop=True) for c in text_cols]
        te_series_list = [x_te[c].fillna("").astype(str).str.slice(0, 512).reset_index(drop=True) for c in text_cols]

    tr_blocks: list[np.ndarray] = []
    te_blocks: list[np.ndarray] = []
    k_per_col = max(4, min(int(n_components), max(4, int(n_components) // max(len(tr_series_list), 1) if len(tr_series_list) > 2 else int(n_components))))
    for s_tr, s_te in zip(tr_series_list, te_series_list):
        if s_tr.nunique() < 2:
            continue
        enc = StringEncoder(n_components=min(k_per_col, max(2, s_tr.nunique() - 1)))
        try:
            z_tr = np.asarray(enc.fit_transform(s_tr), dtype=np.float32)
            z_te = np.asarray(enc.transform(s_te), dtype=np.float32)
            tr_blocks.append(z_tr)
            te_blocks.append(z_te)
        except Exception:
            continue
    if not tr_blocks:
        return np.zeros((len(x_tr), 0), dtype=np.float32), np.zeros((len(x_te), 0), dtype=np.float32)
    Z_tr = np.nan_to_num(np.hstack(tr_blocks), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Z_te = np.nan_to_num(np.hstack(te_blocks), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return Z_tr, Z_te


def _has_nonconstant_feature(df: pd.DataFrame) -> bool:
    if df.shape[1] == 0:
        return False
    for c in df.columns:
        if df[c].nunique(dropna=True) > 1:
            return True
    return False


def _constant_prior_predictions(y_tr: np.ndarray, n_te: int, task_type: SupervisedTask) -> np.ndarray:
    if task_type == SupervisedTask.REGRESSION:
        return np.full(n_te, float(np.mean(y_tr)), dtype=np.float64)
    if task_type == SupervisedTask.BINARY:
        p1 = float(np.mean(y_tr == 1))
        return np.full(n_te, p1, dtype=np.float64)
    n_cls = int(np.max(y_tr)) + 1
    priors = np.bincount(y_tr.astype(np.int64), minlength=n_cls).astype(np.float64)
    priors = priors / max(priors.sum(), 1.0)
    return np.tile(priors[None, :], (n_te, 1))


def _fit_predict_tabpfn35(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    df_te: pd.DataFrame,
    task_type: SupervisedTask,
    cat_cols: list[str],
) -> tuple[np.ndarray, float]:
    """Run local TabPFN-3.5-Fast (n_estimators=4, fit_mode='fit_with_cache') on GPU."""
    t0 = time.perf_counter()
    if not _has_nonconstant_feature(df_tr):
        return _constant_prior_predictions(y_tr, len(df_te), task_type), float(time.perf_counter() - t0)
    cat_idx = [i for i, c in enumerate(df_tr.columns) if c in cat_cols]
    is_cls = task_type != SupervisedTask.REGRESSION
    model_cls = TabPFNClassifier if is_cls else TabPFNRegressor

    ver = getattr(ModelVersion, "V3_5_FAST", None) or getattr(ModelVersion, "V3_5", None) or ModelVersion.V2_5
    try:
        model = model_cls.create_default_for_version(
            ver,
            n_estimators=4,
            fit_mode="fit_with_cache",
            inference_precision="autocast",
            random_state=SEED,
            categorical_features_indices=cat_idx or None,
            ignore_pretraining_limits=True,
            device="cuda",
        )
    except TypeError:
        model = model_cls.create_default_for_version(
            ver,
            n_estimators=4,
            random_state=SEED,
            categorical_features_indices=cat_idx or None,
            ignore_pretraining_limits=True,
            device="cuda",
        )

    model.fit(df_tr, y_tr)
    if is_cls:
        preds = model.predict_proba(df_te)
        if task_type == SupervisedTask.BINARY and preds.ndim == 2:
            preds = preds[:, 1]
    else:
        preds = model.predict(df_te)

    elapsed = time.perf_counter() - t0
    del model
    torch.cuda.empty_cache()
    return np.asarray(preds, dtype=np.float64), float(elapsed)


def _eval_predictions(task_type: SupervisedTask, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    sc = mb_score(task_type, y_true, y_pred)
    out = {
        "metric": sc.metric,
        "test_score": float(sc.test_score),
        "test_error": float(sc.test_error),
    }
    if task_type == SupervisedTask.BINARY:
        p = np.clip(y_pred[:, 1] if y_pred.ndim == 2 else y_pred, 1e-7, 1.0 - 1e-7)
        out["roc_auc"] = float(roc_auc_score(y_true, p))
        out["log_loss"] = float(log_loss(y_true, p, labels=[0, 1]))
    elif task_type == SupervisedTask.MULTICLASS:
        P = np.clip(y_pred, 1e-7, 1.0)
        P = P / P.sum(axis=1, keepdims=True)
        n_cls = P.shape[1]
        out["log_loss"] = float(log_loss(y_true, P, labels=list(range(n_cls))))
        try:
            out["macro_roc_auc"] = float(roc_auc_score(y_true, P, multi_class="ovr", average="macro", labels=list(range(n_cls))))
        except Exception:
            out["macro_roc_auc"] = float("nan")
    else:
        out["rmse"] = float(root_mean_squared_error(y_true, y_pred))
        out["r2"] = float(r2_score(y_true, y_pred))
    return out


def _build_all_rungs_for_split(
    df_tab_tr: pd.DataFrame,
    df_tab_te: pd.DataFrame,
    X_num_tr: np.ndarray,
    X_num_te: np.ndarray,
    y_tr: np.ndarray,
    task_str: str,
    E_img_tr: np.ndarray | None,
    E_img_te: np.ndarray | None,
    E_txt_tr: np.ndarray | None,
    E_txt_te: np.ndarray | None,
    raw_texts_tr: list[str] | None,
    raw_texts_te: list[str] | None,
    x_raw_tr: pd.DataFrame,
    x_raw_te: pd.DataFrame,
    text_cols: list[str],
    seed: int = SEED,
    compute_l2: bool = True,
    compute_l3a: bool = True,
) -> dict[str, Any]:
    """Build exact feature matrices for all 7 rungs cleanly without any test leakage."""
    n_tr = len(y_tr)
    n_te = len(df_tab_te)
    p_tab = X_num_tr.shape[1]
    n_classes = int(len(np.unique(y_tr))) if task_str != "regression" else 1
    budget = compute_adaptive_budget(n_train=n_tr, p_tab=p_tab, task=task_str, n_classes=n_classes)
    k_total = budget["k_total"]

    # Concatenate embeddings if both modalities present
    emb_tr_parts, emb_te_parts = [], []
    if E_img_tr is not None and E_img_tr.shape[1] > 0:
        emb_tr_parts.append(E_img_tr.astype(np.float64))
        emb_te_parts.append(E_img_te.astype(np.float64))
    if E_txt_tr is not None and E_txt_tr.shape[1] > 0:
        emb_tr_parts.append(E_txt_tr.astype(np.float64))
        emb_te_parts.append(E_txt_te.astype(np.float64))
    E_all_tr = np.hstack(emb_tr_parts) if emb_tr_parts else np.zeros((n_tr, 0), dtype=np.float64)
    E_all_te = np.hstack(emb_te_parts) if emb_te_parts else np.zeros((n_te, 0), dtype=np.float64)

    # L2: Sparse lexical skrub.StringEncoder(12)
    if compute_l2:
        l2_tr, l2_te = _fit_skrub_string_encoder(x_raw_tr, x_raw_te, text_cols, n_components=12)
    else:
        l2_tr, l2_te = np.zeros((n_tr, 0), dtype=np.float32), np.zeros((n_te, 0), dtype=np.float32)

    # L3a: Naive StandardScaler + Unrotated PCA(30) per modality (standard starter trap)
    l3a_tr_parts, l3a_te_parts = [], []
    if compute_l3a:
        for e_tr_m, e_te_m in ((E_img_tr, E_img_te), (E_txt_tr, E_txt_te)):
            if e_tr_m is not None and e_tr_m.shape[1] > 0:
                z_tr, z_te = fit_transform_rofe_pca(
                    e_tr_m, e_te_m, k=30, scale_before_pca=True, seed=seed, apply_r2=False, apply_haar=False
                )
                l3a_tr_parts.append(z_tr)
                l3a_te_parts.append(z_te)
    l3a_tr = np.hstack(l3a_tr_parts) if l3a_tr_parts else np.zeros((n_tr, 0), dtype=np.float32)
    l3a_te = np.hstack(l3a_te_parts) if l3a_te_parts else np.zeros((n_te, 0), dtype=np.float32)

    # L3b: Anti-Whitening R2 + StandardScaler + RoFE-PCA(k_adaptive)
    l3b_tr, l3b_te = fit_transform_rofe_pca(
        E_all_tr, E_all_te, k=k_total, scale_before_pca=True, seed=seed, apply_r2=True, apply_haar=True
    )

    # Supervised + Geometric blocks computed once and cleanly sliced for L4 vs L4_ungated vs L5
    ph_info = detect_placeholder_cluster(E_all_tr, seed=seed) if E_all_tr.shape[1] > 0 else {
        "placeholder_frac": 0.0,
        "is_placeholder_dominated": False,
    }
    sup_tr, sup_te, sup_diag = fit_transform_nested_supervised_block(
        X_tab_tr=X_num_tr,
        X_tab_te=X_num_te,
        E_tr=E_all_tr,
        E_te=E_all_te,
        y_tr=y_tr,
        task=task_str,
        n_splits=5,
        s_pls=2,
        seed=seed,
        apply_r2=True,
        return_diagnostics=True,
    )
    direct_tr = sup_diag["direct_oof"].astype(np.float32)
    direct_te = sup_diag["direct_te"].astype(np.float32)
    fwl_tr = sup_diag["fwl_oof"].astype(np.float32)
    fwl_te = sup_diag["fwl_te"].astype(np.float32)
    pls_tr = sup_diag["pls_oof"].astype(np.float32)
    pls_te = sup_diag["pls_te"].astype(np.float32)

    # L4: Nested OOF Linear Probe + Procrustes LightTAR Reg-PLS + R2+RoFE-PCA (no FWL/kNN/gate)
    l4_core_tr = np.hstack([direct_tr, pls_tr])
    l4_core_te = np.hstack([direct_te, pls_te])
    if l4_core_tr.shape[1] > budget["k_core"]:
        l4_core_tr = l4_core_tr[:, : budget["k_core"]]
        l4_core_te = l4_core_te[:, : budget["k_core"]]
    k_rofe_l4 = max(0, k_total - l4_core_tr.shape[1])
    if k_rofe_l4 > 0 and E_all_tr.shape[1] > 0:
        rofe_l4_tr, rofe_l4_te = fit_transform_rofe_pca(
            E_all_tr, E_all_te, k=k_rofe_l4, scale_before_pca=True, seed=seed, apply_r2=True, apply_haar=True
        )
        l4_tr = np.hstack([l4_core_tr, rofe_l4_tr])
        l4_te = np.hstack([l4_core_te, rofe_l4_te])
    else:
        l4_tr, l4_te = l4_core_tr, l4_core_te

    # L4_ungated (Full OrthoMM features BEFORE Stage 3 Nadeau-Bengio Lift Gate)
    knn_tr, knn_te, knn_diag = fit_transform_loo_knn_and_density(
        E_tr=E_all_tr, y_tr=y_tr, E_te=E_all_te, task=task_str, k_list=(5, 25), apply_r2=True
    )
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
    full_core_tr_raw = np.hstack([b for b in (direct_tr, fwl_tr, pls_tr, knn_tr, surf_tr) if b.shape[1] > 0])
    full_core_te_raw = np.hstack([b for b in (direct_te, fwl_te, pls_te, knn_te, surf_te) if b.shape[1] > 0])

    k_core_lim = budget["k_core"]
    if full_core_tr_raw.shape[1] > k_core_lim:
        n_keep = max(1, k_core_lim - 2)
        tail_k = k_core_lim - n_keep
        tail_tr, tail_te = fit_transform_rofe_pca(
            full_core_tr_raw[:, n_keep:],
            full_core_te_raw[:, n_keep:],
            k=tail_k,
            scale_before_pca=True,
            seed=seed + 31,
            apply_r2=False,
            apply_haar=True,
        )
        full_core_tr = np.hstack([full_core_tr_raw[:, :n_keep], tail_tr])
        full_core_te = np.hstack([full_core_te_raw[:, :n_keep], tail_te])
    else:
        full_core_tr, full_core_te = full_core_tr_raw, full_core_te_raw

    k_rofe_l5 = max(0, k_total - full_core_tr.shape[1])
    if k_rofe_l5 > 0 and E_all_tr.shape[1] > 0 and not ph_info["is_placeholder_dominated"]:
        rofe_l5_tr, rofe_l5_te = fit_transform_rofe_pca(
            E_all_tr, E_all_te, k=k_rofe_l5, scale_before_pca=True, seed=seed, apply_r2=True, apply_haar=True
        )
        l4_full_tr = np.hstack([full_core_tr, rofe_l5_tr])
        l4_full_te = np.hstack([full_core_te, rofe_l5_te])
    else:
        l4_full_tr, l4_full_te = full_core_tr, full_core_te

    # Stage 3 Nadeau-Bengio Lift Gate
    gate = evaluate_nadeau_bengio_gate(
        X_tab_tr=X_num_tr,
        X_mm_tr=l4_full_tr,
        y_tr=y_tr,
        task=task_str,
        n_splits=5,
        seed=seed,
    )
    # If dataset has ZERO structured features (p_tab == 0), never drop multimodal entirely
    if p_tab == 0 and not gate["passed"]:
        gate["passed"] = True
        gate["alpha_B"] = 1.0
        gate["override_reason"] = "p_tab==0_no_structured_fallback"

    if gate["passed"]:
        alpha = np.float32(gate["alpha_B"])
        l5_tr = l4_full_tr * alpha
        l5_te = l4_full_te * alpha
    else:
        l5_tr = np.zeros((n_tr, 0), dtype=np.float32)
        l5_te = np.zeros((n_te, 0), dtype=np.float32)

    return {
        "budget": budget,
        "placeholder": ph_info,
        "knn_diag": knn_diag,
        "gate": gate,
        "k_l3a": int(l3a_tr.shape[1]),
        "k_l5": int(l5_tr.shape[1]),
        "dfs": {
            "L0": (df_tab_tr, df_tab_te),
            "L2": (_append_mm_df(df_tab_tr, l2_tr, "l2_str"), _append_mm_df(df_tab_te, l2_te, "l2_str")),
            "L3a": (_append_mm_df(df_tab_tr, l3a_tr, "l3a_pca"), _append_mm_df(df_tab_te, l3a_te, "l3a_pca")),
            "L3b": (_append_mm_df(df_tab_tr, l3b_tr, "l3b_rofe"), _append_mm_df(df_tab_te, l3b_te, "l3b_rofe")),
            "L4": (_append_mm_df(df_tab_tr, l4_tr, "l4_oof"), _append_mm_df(df_tab_te, l4_te, "l4_oof")),
            "L4_full": (_append_mm_df(df_tab_tr, l4_full_tr, "l5_omm"), _append_mm_df(df_tab_te, l4_full_te, "l5_omm")),
            "L5": (_append_mm_df(df_tab_tr, l5_tr, "l5_omm"), _append_mm_df(df_tab_te, l5_te, "l5_omm")),
        },
        "has_l2": l2_tr.shape[1] > 0,
    }


def _save_bundle(
    path: Path,
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    meta: dict[str, Any],
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    df_tr.to_parquet(path / "X_train.parquet", index=False)
    df_te.to_parquet(path / "X_test.parquet", index=False)
    np.savez_compressed(path / "targets.npz", y_train=y_tr, y_test=y_te)
    (path / "meta.json").write_text(json.dumps(meta, indent=2))


def run_core40_stage1a() -> list[dict[str, Any]]:
    core = multabench.list_datasets(tier="core")
    all_records: list[dict[str, Any]] = []

    for idx, d_info in enumerate(core, start=1):
        ds_name = d_info.id.name
        modality = d_info.modality.value
        task_enum = d_info.task
        task_str = task_enum.name.lower()
        ckpt_path = PER_DS_DIR / f"{ds_name}.json"

        if ckpt_path.exists():
            rec = json.loads(ckpt_path.read_text())
            if len(rec.get("folds", {})) == 3:
                print(f"[{_ts()}] [{idx:02d}/40] SKIP cached {ds_name}", flush=True)
                all_records.append(rec)
                continue

        print(f"[{_ts()}] [{idx:02d}/40] START {ds_name} ({modality}, {task_str})", flush=True)
        t_ds = time.perf_counter()
        ds_rec: dict[str, Any] = {
            "id": ds_name,
            "modality": modality,
            "task": task_str,
            "folds": {},
        }

        for fold in (0, 1, 2):
            t_f = time.perf_counter()
            sp = multabench.load_split(d_info.id, fold=fold, size=Size.TEN_K, with_image_files=False)
            y_tr_raw = np.asarray(sp.y_train)
            y_te_raw = np.asarray(sp.y_test)
            if task_enum == SupervisedTask.REGRESSION:
                y_tr = y_tr_raw.astype(np.float64)
                y_te = y_te_raw.astype(np.float64)
            else:
                # Encode labels cleanly to 0..K-1 (handles {-1, 1}, strings, non-contiguous ints)
                uniq_tr = sorted(pd.unique(pd.Series(y_tr_raw).dropna()).tolist(), key=lambda x: str(x))
                c_map = {v: i for i, v in enumerate(uniq_tr)}
                y_tr = np.array([c_map[v] for v in y_tr_raw], dtype=np.int64)
                y_te = np.array([c_map.get(v, 0) for v in y_te_raw], dtype=np.int64)

            # Load official cached base embeddings
            E_img_tr = E_img_te = E_txt_tr = E_txt_te = None
            text_cols_emb: list[str] = []
            if modality in ("image", "image-text"):
                emb_i = multabench.load_embeddings(d_info.id, fold=fold, size=Size.TEN_K, encoder="dino-small")
                E_img_tr = np.hstack([np.asarray(v, dtype=np.float32) for v in emb_i.train.values()])
                E_img_te = np.hstack([np.asarray(v, dtype=np.float32) for v in emb_i.test.values()])
            if modality in ("text", "image-text"):
                emb_t = multabench.load_embeddings(d_info.id, fold=fold, size=Size.TEN_K, encoder="e5-small")
                text_cols_emb = list(emb_t.meta.get("features", list(emb_t.train.keys())))
                E_txt_tr = np.hstack([np.asarray(v, dtype=np.float32) for v in emb_t.train.values()])
                E_txt_te = np.hstack([np.asarray(v, dtype=np.float32) for v in emb_t.test.values()])

            struct_cols, text_cols = _extract_struct_and_text_cols(
                sp.x_train, sp.x_test, sp.image_column, text_cols_emb, modality
            )
            df_tab_tr, df_tab_te, X_num_tr, X_num_te, cat_cols = _prep_tab_frames(sp.x_train, sp.x_test, struct_cols)
            raw_texts_tr = (
                sp.x_train[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist() if text_cols else None
            )
            raw_texts_te = (
                sp.x_test[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist() if text_cols else None
            )

            t_feat0 = time.perf_counter()
            built = _build_all_rungs_for_split(
                df_tab_tr=df_tab_tr,
                df_tab_te=df_tab_te,
                X_num_tr=X_num_tr,
                X_num_te=X_num_te,
                y_tr=y_tr,
                task_str=task_str,
                E_img_tr=E_img_tr,
                E_img_te=E_img_te,
                E_txt_tr=E_txt_tr,
                E_txt_te=E_txt_te,
                raw_texts_tr=raw_texts_tr,
                raw_texts_te=raw_texts_te,
                x_raw_tr=sp.x_train,
                x_raw_te=sp.x_test,
                text_cols=text_cols,
                seed=SEED + fold,
            )
            feat_sec = time.perf_counter() - t_feat0

            # Run TabPFN-3.5-Fast across all rungs cleanly (reusing exact L0 or L4_full when L5 is identical)
            rung_metrics: dict[str, Any] = {}
            pred_cache: dict[str, tuple[np.ndarray, float]] = {}
            rungs_to_run = ["L0", "L3a", "L3b", "L4", "L4_full"]
            if built["has_l2"]:
                rungs_to_run.insert(1, "L2")

            for r_name in rungs_to_run:
                d_tr, d_te = built["dfs"][r_name]
                preds, sec = _fit_predict_tabpfn35(d_tr, y_tr, d_te, task_enum, cat_cols)
                pred_cache[r_name] = (preds, sec)
                m = _eval_predictions(task_enum, y_te, preds)
                m["fit_predict_sec"] = round(sec, 3)
                m["n_cols"] = int(d_tr.shape[1])
                rung_metrics[r_name] = m

            # L5: if gate rejected -> identical to L0; if gate passed with alpha_B == 1.0 -> identical to L4_full; else run shrunk L5
            gate = built["gate"]
            if not gate["passed"]:
                l5_m = dict(rung_metrics["L0"])
                l5_m["n_cols"] = int(built["dfs"]["L5"][0].shape[1])
                l5_m["reused_from"] = "L0_gate_rejected"
                rung_metrics["L5"] = l5_m
            elif gate["alpha_B"] >= 0.9999:
                l5_m = dict(rung_metrics["L4_full"])
                l5_m["n_cols"] = int(built["dfs"]["L5"][0].shape[1])
                l5_m["reused_from"] = "L4_full_gate_passed"
                rung_metrics["L5"] = l5_m
            else:
                d_tr, d_te = built["dfs"]["L5"]
                preds, sec = _fit_predict_tabpfn35(d_tr, y_tr, d_te, task_enum, cat_cols)
                m = _eval_predictions(task_enum, y_te, preds)
                m["fit_predict_sec"] = round(sec, 3)
                m["n_cols"] = int(d_tr.shape[1])
                m["reused_from"] = "L5_eb_shrunk"
                rung_metrics["L5"] = m

            # Export compact Stage 1C bundles (L0 + L5 across all 3 folds; L3a on fold 0; L1 + L5+Native on Text-20 fold 0)
            base_meta = {
                "id": ds_name,
                "fold": fold,
                "modality": modality,
                "task": task_str,
                "cat_cols": cat_cols,
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "n_struct": int(len(struct_cols)),
                "n_text": int(len(text_cols)),
                "gate": gate,
                "budget": built["budget"],
            }
            _save_bundle(CORE40_BUNDLE_DIR / ds_name / f"f{fold}_L0", *built["dfs"]["L0"], y_tr, y_te, {**base_meta, "arm": "L0"})
            _save_bundle(CORE40_BUNDLE_DIR / ds_name / f"f{fold}_L5", *built["dfs"]["L5"], y_tr, y_te, {**base_meta, "arm": "L5"})
            if fold == 0:
                _save_bundle(CORE40_BUNDLE_DIR / ds_name / "f0_L3a", *built["dfs"]["L3a"], y_tr, y_te, {**base_meta, "arm": "L3a"})
                if modality == "text":
                    df_l1_tr = _append_native_text_df(df_tab_tr, sp.x_train, text_cols)
                    df_l1_te = _append_native_text_df(df_tab_te, sp.x_test, text_cols)
                    df_l5n_tr = _append_native_text_df(built["dfs"]["L5"][0], sp.x_train, text_cols)
                    df_l5n_te = _append_native_text_df(built["dfs"]["L5"][1], sp.x_test, text_cols)
                    _save_bundle(CORE40_BUNDLE_DIR / ds_name / "f0_L1", df_l1_tr, df_l1_te, y_tr, y_te, {**base_meta, "arm": "L1_native", "text_cols": text_cols})
                    _save_bundle(CORE40_BUNDLE_DIR / ds_name / "f0_L5_native", df_l5n_tr, df_l5n_te, y_tr, y_te, {**base_meta, "arm": "L5_plus_native", "text_cols": text_cols})

            ds_rec["folds"][str(fold)] = {
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "n_struct": int(len(struct_cols)),
                "n_text": int(len(text_cols)),
                "k_l3a": built["k_l3a"],
                "k_l5": built["k_l5"],
                "budget": built["budget"],
                "placeholder": built["placeholder"],
                "gate": gate,
                "feature_build_sec": round(feat_sec, 3),
                "rungs": rung_metrics,
                "fold_wall_sec": round(time.perf_counter() - t_f, 2),
            }
            print(
                f"  [{_ts()}] {ds_name} f{fold}: "
                f"L0={rung_metrics['L0']['test_score']:.4f} "
                f"L3a={rung_metrics['L3a']['test_score']:.4f} "
                f"L3b={rung_metrics['L3b']['test_score']:.4f} "
                f"L4={rung_metrics['L4']['test_score']:.4f} "
                f"L5={rung_metrics['L5']['test_score']:.4f} "
                f"(gate={gate['passed']}, k={built['k_l5']}/{built['k_l3a']}, {time.perf_counter()-t_f:.1f}s)",
                flush=True,
            )

        ds_rec["total_sec"] = round(time.perf_counter() - t_ds, 2)
        PER_DS_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(json.dumps(ds_rec, indent=2))
        all_records.append(ds_rec)
        gc.collect()

    return all_records


def run_strable12_bundles() -> list[dict[str, Any]]:
    """Extract BAAI/bge-small-en-v1.5 on T4 GPU for STRABLE-12 Fold 0 and export Stage 1C bundles + TabPFN-3.5 reference."""
    from sentence_transformers import SentenceTransformer

    manifest_path = WORK_DIR / "strable_12_manifest.json"
    st_manifest = json.loads(manifest_path.read_text())
    tables = st_manifest["tables"]
    ckpt_path = OUT_DIR / "strable12_tabpfn35_ref.json"

    print(f"[{_ts()}] Loading BAAI/bge-small-en-v1.5 on CUDA for STRABLE-12...", flush=True)
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")

    st_records: list[dict[str, Any]] = []
    for i, t_meta in enumerate(tables, start=1):
        tbl = t_meta["table"]
        group = t_meta["group"]
        df, y_raw, task_str = strable.load_table(tbl)
        folds = strable.get_folds(tbl)
        tr_mask = folds != 0
        te_mask = folds == 0

        # Encode targets cleanly
        if task_str == "regression":
            y_all = np.asarray(y_raw, dtype=np.float64)
            task_enum = SupervisedTask.REGRESSION
        else:
            cats = pd.Index(pd.Series(y_raw[tr_mask]).dropna().unique())
            c_map = {c: idx for idx, c in enumerate(cats)}
            y_all = np.array([c_map.get(v, 0) for v in y_raw], dtype=np.int64)
            task_enum = SupervisedTask.BINARY if task_str == "binary" else SupervisedTask.MULTICLASS

        # Drop rows with NaN target if any
        valid = ~pd.isna(y_raw)
        tr_idx = np.where(tr_mask & valid)[0]
        te_idx = np.where(te_mask & valid)[0]
        x_tr_raw = df.iloc[tr_idx].reset_index(drop=True)
        x_te_raw = df.iloc[te_idx].reset_index(drop=True)
        y_tr = y_all[tr_idx]
        y_te = y_all[te_idx]

        str_cols = list(t_meta["string_col_types"].keys())
        str_cols = [c for c in str_cols if c in x_tr_raw.columns]
        struct_cols = [c for c in x_tr_raw.columns if c not in set(str_cols)]

        df_tab_tr, df_tab_te, X_num_tr, X_num_te, cat_cols = _prep_tab_frames(x_tr_raw, x_te_raw, struct_cols)
        raw_texts_tr = x_tr_raw[str_cols].fillna("").astype(str).agg(" | ".join, axis=1).tolist()
        raw_texts_te = x_te_raw[str_cols].fillna("").astype(str).agg(" | ".join, axis=1).tolist()

        t_e0 = time.perf_counter()
        E_tr = bge.encode(raw_texts_tr, batch_size=256, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
        E_te = bge.encode(raw_texts_te, batch_size=256, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
        emb_sec = time.perf_counter() - t_e0

        built = _build_all_rungs_for_split(
            df_tab_tr=df_tab_tr,
            df_tab_te=df_tab_te,
            X_num_tr=X_num_tr,
            X_num_te=X_num_te,
            y_tr=y_tr,
            task_str=task_str,
            E_img_tr=None,
            E_img_te=None,
            E_txt_tr=E_tr,
            E_txt_te=E_te,
            raw_texts_tr=raw_texts_tr,
            raw_texts_te=raw_texts_te,
            x_raw_tr=x_tr_raw,
            x_raw_te=x_te_raw,
            text_cols=str_cols,
            seed=SEED,
        )

        df_l1_tr = _append_native_text_df(df_tab_tr, x_tr_raw, str_cols)
        df_l1_te = _append_native_text_df(df_tab_te, x_te_raw, str_cols)
        df_l5n_tr = _append_native_text_df(built["dfs"]["L5"][0], x_tr_raw, str_cols)
        df_l5n_te = _append_native_text_df(built["dfs"]["L5"][1], x_te_raw, str_cols)

        base_meta = {
            "table": tbl,
            "group": group,
            "task": task_str,
            "cat_cols": cat_cols,
            "text_cols": str_cols,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "gate": built["gate"],
            "budget": built["budget"],
            "bge_embed_sec": round(emb_sec, 2),
        }
        _save_bundle(STRABLE_BUNDLE_DIR / tbl / "f0_L0", *built["dfs"]["L0"], y_tr, y_te, {**base_meta, "arm": "L0"})
        _save_bundle(STRABLE_BUNDLE_DIR / tbl / "f0_L1", df_l1_tr, df_l1_te, y_tr, y_te, {**base_meta, "arm": "L1_native"})
        _save_bundle(STRABLE_BUNDLE_DIR / tbl / "f0_L2", *built["dfs"]["L2"], y_tr, y_te, {**base_meta, "arm": "L2_skrub"})
        _save_bundle(STRABLE_BUNDLE_DIR / tbl / "f0_L5", *built["dfs"]["L5"], y_tr, y_te, {**base_meta, "arm": "L5_orthomm"})
        _save_bundle(STRABLE_BUNDLE_DIR / tbl / "f0_L5_native", df_l5n_tr, df_l5n_te, y_tr, y_te, {**base_meta, "arm": "L5_plus_native"})

        # Quick TabPFN-3.5-Fast reference on L0, L2, L5
        ref_scores = {}
        for arm in ("L0", "L2", "L5"):
            d_tr, d_te = built["dfs"][arm]
            preds, sec = _fit_predict_tabpfn35(d_tr, y_tr, d_te, task_enum, cat_cols)
            m = _eval_predictions(task_enum, y_te, preds)
            m["sec"] = round(sec, 2)
            ref_scores[arm] = m

        rec = {
            "table": tbl,
            "group": group,
            "task": task_str,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "bge_embed_sec": round(emb_sec, 2),
            "gate": built["gate"],
            "tabpfn35_ref": ref_scores,
        }
        st_records.append(rec)
        print(
            f"  [{_ts()}] STRABLE [{i:02d}/12] {tbl} ({group}): "
            f"L0={ref_scores['L0']['test_score']:.4f} L2={ref_scores['L2']['test_score']:.4f} "
            f"L5={ref_scores['L5']['test_score']:.4f} (gate={built['gate']['passed']}, bge={emb_sec:.1f}s)",
            flush=True,
        )

    del bge
    torch.cuda.empty_cache()
    ckpt_path.write_text(json.dumps(st_records, indent=2))
    return st_records


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [round(float(x), 6) for x in adj]


def summarize_stage1a(core_records: list[dict[str, Any]], strable_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute dataset-level 3-fold paired stats, normalized scores, Friedman, Holm-Wilcoxon, and gate telemetry."""
    rungs = ["L0", "L3a", "L3b", "L4", "L4_full", "L5"]
    ds_means: list[dict[str, Any]] = []

    for rec in core_records:
        folds = rec["folds"]
        row: dict[str, Any] = {
            "id": rec["id"],
            "modality": rec["modality"],
            "task": rec["task"],
            "metric": folds["0"]["rungs"]["L0"]["metric"],
            "n_train": folds["0"]["n_train"],
            "n_struct": folds["0"]["n_struct"],
            "k_l3a": folds["0"]["k_l3a"],
            "k_l5_mean": round(float(np.mean([folds[str(f)]["k_l5"] for f in (0, 1, 2)])), 2),
            "gate_pass_folds": int(sum(1 for f in (0, 1, 2) if folds[str(f)]["gate"]["passed"])),
        }
        for r in rungs + ["L2"]:
            vals = [folds[str(f)]["rungs"][r]["test_score"] for f in (0, 1, 2) if r in folds[str(f)]["rungs"]]
            if vals:
                row[f"{r}_score"] = float(np.mean(vals))
                row[f"{r}_err"] = float(np.mean([folds[str(f)]["rungs"][r]["test_error"] for f in (0, 1, 2) if r in folds[str(f)]["rungs"]]))
        # Normalized score per dataset across the 6 universal rungs: 0 = worst, 1 = best
        scores_6 = [row[f"{r}_score"] for r in rungs]
        lo, hi = min(scores_6), max(scores_6)
        span = hi - lo
        for r in rungs:
            row[f"{r}_norm"] = float((row[f"{r}_score"] - lo) / span) if span > 1e-12 else 0.5
        # Relative error improvement vs L0 (positive = better than Drop-MM)
        e0 = max(abs(row["L0_err"]), 1e-9)
        for r in rungs:
            row[f"{r}_rel_imp_vs_L0"] = float((row["L0_err"] - row[f"{r}_err"]) / e0)
        ds_means.append(row)

    # Friedman test across the 6 universal rungs on dataset-level normalized scores (N=40)
    norm_matrix = np.array([[r[f"{rg}_norm"] for rg in rungs] for r in ds_means], dtype=np.float64)
    fried_stat, fried_p = friedmanchisquare(*[norm_matrix[:, j] for j in range(len(rungs))])

    # Pairwise Holm-Wilcoxon tests vs L0 and consecutive rungs
    pairs = [
        ("L3a", "L0"),
        ("L3b", "L3a"),
        ("L4", "L3b"),
        ("L4_full", "L4"),
        ("L5", "L4_full"),
        ("L5", "L3a"),
        ("L5", "L0"),
    ]
    pair_results = []
    raw_ps = []
    for a, b in pairs:
        diffs = np.array([r[f"{a}_score"] - r[f"{b}_score"] for r in ds_means], dtype=np.float64)
        rel_diffs = np.array([r[f"{a}_rel_imp_vs_L0"] - r[f"{b}_rel_imp_vs_L0"] for r in ds_means], dtype=np.float64)
        wins = int(np.sum(diffs > 1e-6))
        losses = int(np.sum(diffs < -1e-6))
        ties = int(len(diffs) - wins - losses)
        nz = diffs[np.abs(diffs) > 1e-12]
        if len(nz) >= 3:
            # Wilcoxon on signed normalized rank/rel diffs (scale-invariant across RMSE/AUC/LL)
            nz_rel = rel_diffs[np.abs(diffs) > 1e-12]
            w_stat, p_val = wilcoxon(nz_rel, alternative="two-sided")
        else:
            w_stat, p_val = 0.0, 1.0
        raw_ps.append(float(p_val))
        pair_results.append(
            {
                "contrast": f"{a}_vs_{b}",
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "mean_norm_delta": round(float(np.mean([r[f"{a}_norm"] - r[f"{b}_norm"] for r in ds_means])), 5),
                "median_rel_err_delta": round(float(np.median(rel_diffs)), 5),
                "wilcoxon_stat": round(float(w_stat), 3),
                "p_raw": round(float(p_val), 6),
            }
        )
    adj_ps = _holm_adjust(raw_ps)
    for pr, pa in zip(pair_results, adj_ps):
        pr["p_holm"] = pa

    # Honest negative-transfer & Stage 3 gate telemetry
    l3a_hurt = [r for r in ds_means if r["L3a_score"] < r["L0_score"] - 1e-6]
    l4full_hurt = [r for r in ds_means if r["L4_full_score"] < r["L0_score"] - 1e-6]
    l5_hurt = [r for r in ds_means if r["L5_score"] < r["L0_score"] - 1e-6]
    gate_rejected_folds = sum(3 - r["gate_pass_folds"] for r in ds_means)
    total_folds = 3 * len(ds_means)

    rung_summary = {}
    for rg in rungs:
        rung_summary[rg] = {
            "mean_norm_score": round(float(np.mean([r[f"{rg}_norm"] for r in ds_means])), 5),
            "median_rel_err_imp_vs_L0": round(float(np.median([r[f"{rg}_rel_imp_vs_L0"] for r in ds_means])), 5),
            "wins_vs_L0": int(sum(1 for r in ds_means if r[f"{rg}_score"] > r["L0_score"] + 1e-6)),
            "losses_vs_L0": int(sum(1 for r in ds_means if r[f"{rg}_score"] < r["L0_score"] - 1e-6)),
        }

    # L2 subset summary (datasets with text columns)
    l2_rows = [r for r in ds_means if "L2_score" in r]
    if l2_rows:
        rung_summary["L2_text_subset"] = {
            "n_datasets": len(l2_rows),
            "wins_vs_L0": int(sum(1 for r in l2_rows if r["L2_score"] > r["L0_score"] + 1e-6)),
            "losses_vs_L0": int(sum(1 for r in l2_rows if r["L2_score"] < r["L0_score"] - 1e-6)),
            "L5_wins_vs_L2": int(sum(1 for r in l2_rows if r["L5_score"] > r["L2_score"] + 1e-6)),
        }

    return {
        "model": "TabPFN-3.5-Fast (local GPU, n_estimators=4, fit_with_cache)",
        "api_tokens_spent": 0,
        "n_datasets": len(ds_means),
        "n_folds_per_dataset": 3,
        "total_splits": total_folds,
        "friedman_6rungs": {
            "statistic": round(float(fried_stat), 4),
            "p_value": float(fried_p),
        },
        "rung_summary": rung_summary,
        "pairwise_wilcoxon_holm": pair_results,
        "gate_and_negative_transfer": {
            "total_folds": total_folds,
            "gate_rejected_folds": int(gate_rejected_folds),
            "gate_accept_rate": round(1.0 - gate_rejected_folds / max(total_folds, 1), 4),
            "mean_k_l3a": round(float(np.mean([r["k_l3a"] for r in ds_means])), 2),
            "mean_k_l5": round(float(np.mean([r["k_l5_mean"] for r in ds_means])), 2),
            "n_ds_L3a_hurt_vs_L0": len(l3a_hurt),
            "n_ds_L4full_hurt_vs_L0": len(l4full_hurt),
            "n_ds_L5_hurt_vs_L0": len(l5_hurt),
            "datasets_L3a_hurt": [r["id"] for r in l3a_hurt],
            "datasets_L5_still_hurt": [
                {"id": r["id"], "delta_rel_err": round(r["L5_rel_imp_vs_L0"], 5), "gate_pass_folds": r["gate_pass_folds"]}
                for r in l5_hurt
            ],
        },
        "per_dataset_3fold_means": ds_means,
        "strable12_tabpfn35_ref": strable_records,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PER_DS_DIR.mkdir(parents=True, exist_ok=True)
    CORE40_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    STRABLE_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[{_ts()}] Stage 1A START | CUDA={torch.cuda.is_available()} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    core_records = run_core40_stage1a()
    strable_records = run_strable12_bundles()
    summary = summarize_stage1a(core_records, strable_records)
    summary["total_wall_sec"] = round(time.perf_counter() - t0, 2)

    out_json = OUT_DIR / "phase1_tabpfn35_ablation.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[{_ts()}] Stage 1A COMPLETE in {summary['total_wall_sec']}s -> {out_json}", flush=True)
    print(json.dumps(summary["rung_summary"], indent=2), flush=True)
    print(json.dumps(summary["gate_and_negative_transfer"], indent=2), flush=True)


if __name__ == "__main__":
    main()
