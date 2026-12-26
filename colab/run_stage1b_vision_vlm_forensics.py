"""Stage 1B Cloud GPU Runner: 5 Raw-Image Datasets — Dual Vision (DINOv2 + SigLIP),
Open-Weight VLM Structured Attributes (L6), & 4-Layer Visual Forensics (10 PNG Cards).

Executes strictly on Cloud GPU (0 MB raw image zips on MacBook, 0 paid TabPFN-4 API credits).
Exports compact Stage 1C bundles (L5-Dual on 5 sets, L6 on 3 compact sets),
10 annotated forensic PNG cards (< 120 KB each), and phase1_visual_forensics.json.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

import multabench
from multabench import Size
from multabench.benchmark.metrics import score as mb_score
from multabench.datasets.objects import SupervisedTask
from sentence_transformers import SentenceTransformer
from tabpfn import TabPFNClassifier, TabPFNRegressor
from tabpfn.constants import ModelVersion
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

from orthomm.budget_gate import compute_adaptive_budget, detect_placeholder_cluster, evaluate_nadeau_bengio_gate
from orthomm.neighborhood import compute_cross_modal_and_surface, fit_transform_loo_knn_and_density
from orthomm.rofe import _l2_normalize_rows, _r2_remove_mean_bias, fit_transform_rofe_pca
from orthomm.supervised import RIDGE_ALPHAS, fit_transform_nested_supervised_block

WORK_DIR = Path(os.environ.get("STAGE1B_WORK_DIR", "/content/stage1b_work"))
OUT_DIR = WORK_DIR / "out"
CARDS_DIR = OUT_DIR / "forensic_cards"
BUNDLE_DIR = OUT_DIR / "stage1c_bundles" / "raw_image5"
VLM_CACHE_DIR = WORK_DIR / "vlm_cache"
SEED = 42

RAW_IMAGE_5 = [
    "REG_IMAGE_KHAADI_CLOTHES",
    "REG_IMAGE_MANGO_MASS",
    "MUL_IMAGE_FLOWER_BOUQUETS",
    "REG_IMAGE_AMAZON_BEST_SELLER",
    "MUL_IMAGE_PETFINDER",
]
COMPACT_VLM_3 = {
    "REG_IMAGE_KHAADI_CLOTHES",
    "REG_IMAGE_MANGO_MASS",
    "MUL_IMAGE_FLOWER_BOUQUETS",
}


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _resolve_image_paths(df: pd.DataFrame, image_col: str, image_folder: str | Path) -> list[Path | None]:
    folder = Path(image_folder)
    paths: list[Path | None] = []
    for val in df[image_col].tolist():
        if val is None or (isinstance(val, float) and np.isnan(val)):
            paths.append(None)
            continue
        s = str(val).strip()
        if not s:
            paths.append(None)
            continue
        p = Path(s)
        if p.exists():
            paths.append(p)
        elif (folder / s).exists():
            paths.append(folder / s)
        elif (folder / p.name).exists():
            paths.append(folder / p.name)
        else:
            paths.append(None)
    return paths


def _open_rgb_safe(path: Path | None, size: int = 224) -> tuple[Image.Image, bool]:
    if path is not None and path.exists():
        try:
            with Image.open(path) as im:
                return im.convert("RGB"), True
        except Exception:
            pass
    return Image.new("RGB", (size, size), color=(128, 128, 128)), False


def _prep_tab_and_text(
    x_tr: pd.DataFrame,
    x_te: pd.DataFrame,
    image_col: str,
    modality: str,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str], list[str]]:
    text_cols: list[str] = []
    if modality == "image-text":
        for c in x_tr.columns:
            if c == image_col:
                continue
            dt = x_tr[c].dtype
            if (pd.api.types.is_string_dtype(dt) or dt == object) and not isinstance(dt, pd.CategoricalDtype):
                text_cols.append(c)
    struct_cols = [c for c in x_tr.columns if c != image_col and c not in set(text_cols)]

    if not struct_cols:
        df_tr = pd.DataFrame({"_const_0": np.zeros(len(x_tr), dtype=np.float32)})
        df_te = pd.DataFrame({"_const_0": np.zeros(len(x_te), dtype=np.float32)})
        return df_tr, df_te, np.zeros((len(x_tr), 0), dtype=np.float32), np.zeros((len(x_te), 0), dtype=np.float32), [], text_cols

    df_tr = x_tr[struct_cols].reset_index(drop=True).copy()
    df_te = x_te[struct_cols].reset_index(drop=True).copy()
    cat_cols: list[str] = []
    num_tr_b, num_te_b = [], []

    for c in struct_cols:
        s_tr, s_te = df_tr[c], df_te[c]
        if pd.api.types.is_numeric_dtype(s_tr) and not pd.api.types.is_bool_dtype(s_tr):
            v_tr = pd.to_numeric(s_tr, errors="coerce").to_numpy(dtype=np.float32)
            v_te = pd.to_numeric(s_te, errors="coerce").to_numpy(dtype=np.float32)
            df_tr[c], df_te[c] = v_tr, v_te
            num_tr_b.append(v_tr.reshape(-1, 1))
            num_te_b.append(v_te.reshape(-1, 1))
        else:
            cat_cols.append(c)
            tr_s = s_tr.astype("object").where(s_tr.notna(), "__NA__").astype(str)
            te_s = s_te.astype("object").where(s_te.notna(), "__NA__").astype(str)
            cats = pd.Index(tr_s.unique())
            df_tr[c] = pd.Categorical(tr_s, categories=cats)
            df_te[c] = pd.Categorical(te_s, categories=cats)
            freq = tr_s.value_counts(normalize=True)
            f_tr = tr_s.map(freq).fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
            f_te = te_s.map(freq).fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
            oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            o_tr = oe.fit_transform(tr_s.to_numpy().reshape(-1, 1)).astype(np.float32)
            o_te = oe.transform(te_s.to_numpy().reshape(-1, 1)).astype(np.float32)
            num_tr_b.append(np.hstack([f_tr, o_tr]))
            num_te_b.append(np.hstack([f_te, o_te]))

    X_num_tr = np.hstack(num_tr_b).astype(np.float32) if num_tr_b else np.zeros((len(x_tr), 0), dtype=np.float32)
    X_num_te = np.hstack(num_te_b).astype(np.float32) if num_te_b else np.zeros((len(x_te), 0), dtype=np.float32)
    return df_tr, df_te, X_num_tr, X_num_te, cat_cols, text_cols


def _extract_dinov2(paths: list[Path | None], model, proc, batch_size: int = 64) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    embs = np.zeros((len(paths), 768), dtype=np.float32)
    for start in range(0, len(paths), batch_size):
        end = min(start + batch_size, len(paths))
        imgs, valid = [], []
        for p in paths[start:end]:
            im, ok = _open_rgb_safe(p, 224)
            imgs.append(im)
            valid.append(ok)
        inputs = proc(images=imgs, return_tensors="pt").to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(**inputs)
            cls_vec = out.last_hidden_state[:, 0, :].float().cpu().numpy()
        for i, ok in enumerate(valid):
            if ok:
                embs[start + i] = cls_vec[i]
    sec = time.perf_counter() - t0
    return embs, len(paths) / max(sec, 1e-6)


def _extract_dinov2_patches(path: Path | None, model, proc) -> tuple[Image.Image, np.ndarray]:
    """Extract 16x16 spatial patch tokens (stripping CLS + 4 register tokens) for Layer 4 saliency."""
    im, _ = _open_rgb_safe(path, 224)
    inputs = proc(images=[im], return_tensors="pt").to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        out = model(**inputs)
        hs = out.last_hidden_state[0].float().cpu().numpy()  # (1 + 4 + 256, 768)
    n_reg = getattr(model.config, "num_register_tokens", 4)
    patches = hs[1 + n_reg :, :]  # (256, 768)
    return im, patches


def _extract_siglip(
    paths: list[Path | None],
    texts: list[str] | None,
    model,
    proc,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    t0 = time.perf_counter()
    img_embs = np.zeros((len(paths), 768), dtype=np.float32)
    for start in range(0, len(paths), batch_size):
        end = min(start + batch_size, len(paths))
        imgs, valid = [], []
        for p in paths[start:end]:
            im, ok = _open_rgb_safe(p, 224)
            imgs.append(im)
            valid.append(ok)
        inputs = proc(images=imgs, return_tensors="pt").to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            feats = model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            vec = feats.float().cpu().numpy()
        for i, ok in enumerate(valid):
            if ok:
                img_embs[start + i] = vec[i]

    txt_embs = None
    if texts is not None:
        txt_embs = np.zeros((len(texts), 768), dtype=np.float32)
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            batch_t = [t[:300] if t else "" for t in texts[start:end]]
            inputs = proc(text=batch_t, padding="max_length", truncation=True, return_tensors="pt").to("cuda")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                feats = model.get_text_features(**inputs)
                if not isinstance(feats, torch.Tensor):
                    feats = feats.pooler_output
                txt_embs[start:end] = feats.float().cpu().numpy()

    sec = time.perf_counter() - t0
    return img_embs, txt_embs, len(paths) / max(sec, 1e-6)


def _build_orthomm_blocks(
    X_num_tr: np.ndarray,
    X_num_te: np.ndarray,
    y_tr: np.ndarray,
    task_str: str,
    E_dino_tr: np.ndarray | None,
    E_dino_te: np.ndarray | None,
    E_sig_img_tr: np.ndarray | None,
    E_sig_img_te: np.ndarray | None,
    E_sig_txt_tr: np.ndarray | None,
    E_sig_txt_te: np.ndarray | None,
    E_bge_tr: np.ndarray | None,
    E_bge_te: np.ndarray | None,
    raw_texts_tr: list[str] | None,
    raw_texts_te: list[str] | None,
    mode_tag: str = "dual",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build named OrthoMM blocks so we can run both L5-Dual and exact Layer 2 grouped modality attributions."""
    n_tr, n_te = len(y_tr), len(X_num_te)
    p_tab = X_num_tr.shape[1]
    n_cls = int(len(np.unique(y_tr))) if task_str != "regression" else 1
    budget = compute_adaptive_budget(n_train=n_tr, p_tab=p_tab, task=task_str, n_classes=n_cls)
    k_total = budget["k_total"]

    blocks_tr: dict[str, np.ndarray] = {}
    blocks_te: dict[str, np.ndarray] = {}

    if mode_tag in ("dino", "dual") and E_dino_tr is not None:
        s_tr, s_te = fit_transform_nested_supervised_block(
            X_num_tr, X_num_te, E_dino_tr, E_dino_te, y_tr, task=task_str, n_splits=5, s_pls=1, seed=SEED
        )
        blocks_tr["Img-DINOv2"] = s_tr[:, : min(3, s_tr.shape[1])]
        blocks_te["Img-DINOv2"] = s_te[:, : min(3, s_te.shape[1])]

    if mode_tag in ("siglip", "dual") and E_sig_img_tr is not None:
        s_tr, s_te = fit_transform_nested_supervised_block(
            X_num_tr, X_num_te, E_sig_img_tr, E_sig_img_te, y_tr, task=task_str, n_splits=5, s_pls=1, seed=SEED + 1
        )
        blocks_tr["Img-SigLIP"] = s_tr[:, : min(3, s_tr.shape[1])]
        blocks_te["Img-SigLIP"] = s_te[:, : min(3, s_te.shape[1])]

    if E_bge_tr is not None and E_bge_tr.shape[1] > 0:
        s_tr, s_te = fit_transform_nested_supervised_block(
            X_num_tr, X_num_te, E_bge_tr, E_bge_te, y_tr, task=task_str, n_splits=5, s_pls=1, seed=SEED + 2
        )
        blocks_tr["Text-FWL"] = s_tr[:, : min(3, s_tr.shape[1])]
        blocks_te["Text-FWL"] = s_te[:, : min(3, s_te.shape[1])]

    # Combined embedding for LOO k-NN & R2+RoFE-PCA
    emb_tr_parts, emb_te_parts = [], []
    if mode_tag in ("dino", "dual") and E_dino_tr is not None:
        emb_tr_parts.append(E_dino_tr)
        emb_te_parts.append(E_dino_te)
    if mode_tag in ("siglip", "dual") and E_sig_img_tr is not None:
        emb_tr_parts.append(E_sig_img_tr)
        emb_te_parts.append(E_sig_img_te)
    if E_bge_tr is not None and E_bge_tr.shape[1] > 0:
        emb_tr_parts.append(E_bge_tr)
        emb_te_parts.append(E_bge_te)
    E_joint_tr = np.hstack(emb_tr_parts)
    E_joint_te = np.hstack(emb_te_parts)

    knn_tr, knn_te, knn_diag = fit_transform_loo_knn_and_density(
        E_joint_tr, y_tr, E_joint_te, task=task_str, k_list=(5, 25), apply_r2=True
    )
    blocks_tr["LOO-kNN"] = knn_tr[:, : min(4, knn_tr.shape[1])]
    blocks_te["LOO-kNN"] = knn_te[:, : min(4, knn_te.shape[1])]

    # Cross-modal SigLIP alignment z_align + surface stats
    surf_tr, surf_te = compute_cross_modal_and_surface(
        E_img_vlm_tr=E_sig_img_tr if mode_tag in ("siglip", "dual") else E_dino_tr,
        E_txt_vlm_tr=E_sig_txt_tr if mode_tag in ("siglip", "dual") else None,
        E_img_vlm_te=E_sig_img_te if mode_tag in ("siglip", "dual") else E_dino_te,
        E_txt_vlm_te=E_sig_txt_te if mode_tag in ("siglip", "dual") else None,
        raw_texts_tr=raw_texts_tr,
        raw_texts_te=raw_texts_te,
        n_tr=n_tr,
        n_te=n_te,
    )
    if surf_tr.shape[1] > 0:
        blocks_tr["Cross-Modal"] = surf_tr[:, : min(4, surf_tr.shape[1])]
        blocks_te["Cross-Modal"] = surf_te[:, : min(4, surf_te.shape[1])]

    # Assemble core blocks with exact column ranges for Layer 2 grouped attribution
    col_slices: dict[str, tuple[int, int]] = {}
    tr_list, te_list = [], []
    cur = 0
    # Cap total budget cleanly while keeping every named block represented
    max_core = max(budget["k_core"], 10 if mode_tag == "dual" else 6)
    max_tot = min(32, max(k_total, max_core + 4))
    for bname, btr in blocks_tr.items():
        bte = blocks_te[bname]
        tr_list.append(btr)
        te_list.append(bte)
        col_slices[bname] = (cur, cur + btr.shape[1])
        cur += btr.shape[1]

    k_rofe = max(2, min(8, max_tot - cur))
    rofe_tr, rofe_te = fit_transform_rofe_pca(E_joint_tr, E_joint_te, k=k_rofe, scale_before_pca=True, seed=SEED)
    tr_list.append(rofe_tr)
    te_list.append(rofe_te)
    col_slices["RoFE-PCA"] = (cur, cur + rofe_tr.shape[1])

    mm_tr = np.nan_to_num(np.hstack(tr_list), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    mm_te = np.nan_to_num(np.hstack(te_list), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    gate = evaluate_nadeau_bengio_gate(X_num_tr, mm_tr, y_tr, task=task_str, n_splits=5, seed=SEED)
    # Extract standardized SigLIP z_align if image-text
    z_align_te = None
    if E_sig_img_tr is not None and E_sig_txt_tr is not None and E_sig_img_te is not None and E_sig_txt_te is not None:
        ui_tr, ut_tr = _l2_normalize_rows(E_sig_img_tr), _l2_normalize_rows(E_sig_txt_tr)
        ui_te, ut_te = _l2_normalize_rows(E_sig_img_te), _l2_normalize_rows(E_sig_txt_te)
        c_tr = np.sum(ui_tr * ut_tr, axis=1)
        c_te = np.sum(ui_te * ut_te, axis=1)
        z_align_te = ((c_te - c_tr.mean()) / (c_tr.std() + 1e-8)).astype(np.float32)

    return mm_tr, mm_te, {
        "col_slices": col_slices,
        "gate": gate,
        "knn_diag": knn_diag,
        "placeholder": detect_placeholder_cluster(E_joint_tr, seed=SEED),
        "z_align_te": z_align_te,
        "s_max_te": knn_tr,  # full knn_te[:, -3] is s_max
        "knn_te_full": knn_te,
    }


def _fit_predict_tabpfn35(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    df_te: pd.DataFrame,
    task_enum: SupervisedTask,
    cat_cols: list[str],
) -> np.ndarray:
    has_nonconst = any(df_tr[c].nunique(dropna=True) > 1 for c in df_tr.columns)
    if not has_nonconst:
        if task_enum == SupervisedTask.REGRESSION:
            return np.full(len(df_te), float(np.mean(y_tr)), dtype=np.float64)
        if task_enum == SupervisedTask.BINARY:
            return np.full(len(df_te), float(np.mean(y_tr == 1)), dtype=np.float64)
        n_cls = int(np.max(y_tr)) + 1
        pr = np.bincount(y_tr.astype(np.int64), minlength=n_cls).astype(np.float64)
        pr = pr / max(pr.sum(), 1.0)
        return np.tile(pr[None, :], (len(df_te), 1))

    cat_idx = [i for i, c in enumerate(df_tr.columns) if c in cat_cols]
    is_cls = task_enum != SupervisedTask.REGRESSION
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
    preds = model.predict_proba(df_te) if is_cls else model.predict(df_te)
    if task_enum == SupervisedTask.BINARY and preds.ndim == 2:
        preds = preds[:, 1]
    del model
    torch.cuda.empty_cache()
    return np.asarray(preds, dtype=np.float64)


def _append_df(df_base: pd.DataFrame, arr: np.ndarray, prefix: str) -> pd.DataFrame:
    base = df_base.drop(columns=["_const_0"], errors="ignore").reset_index(drop=True)
    if arr is None or arr.shape[1] == 0:
        return base
    cols = {f"{prefix}_{i}": arr[:, i].astype(np.float32) for i in range(arr.shape[1])}
    return pd.concat([base, pd.DataFrame(cols)], axis=1)


def _load_open_vlm():
    """Load Apache-2.0 Qwen3-VL-4B-Instruct (fallback Qwen2.5-VL-3B-Instruct) cleanly in FP16."""
    from transformers import AutoModelForImageTextToText

    for model_id in ("Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen2.5-VL-3B-Instruct"):
        try:
            print(f"[{_ts()}] Loading VLM {model_id} in FP16...", flush=True)
            proc = AutoProcessor.from_pretrained(model_id, min_pixels=128 * 128, max_pixels=256 * 256)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            model.eval()
            print(f"[{_ts()}] VLM READY: {model_id}", flush=True)
            return model_id, model, proc
        except Exception as exc:
            print(f"[{_ts()}] VLM load fallback ({model_id}): {exc}", flush=True)
    return None, None, None


def _vlm_generate_json(model, proc, image: Image.Image | None, prompt_text: str, max_new_tokens: int = 128) -> str:
    content = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]
    try:
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if image is not None:
        inputs = proc(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
    else:
        inputs = proc(text=[text], padding=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
    return proc.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


def _parse_json_obj(raw: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _run_l6_vlm_for_dataset(
    ds_name: str,
    model_id: str,
    vlm_model,
    vlm_proc,
    x_tr: pd.DataFrame,
    x_te: pd.DataFrame,
    img_tr_paths: list[Path | None],
    img_te_paths: list[Path | None],
    struct_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], float]:
    """Two-phase leak-free VLM extraction: Phase 1 train-only schema discovery (no y_train!), Phase 2 isolated temp=0 row extraction."""
    t0 = time.perf_counter()
    # Phase 1: Train-only schema discovery using 20 X_train rows (strictly withholding y_train!)
    sample_cols = [c for c in struct_cols[:6] if c in x_tr.columns]
    sample_preview = x_tr[sample_cols].head(20).to_dict(orient="records") if sample_cols else []
    schema_prompt = (
        f"You are analyzing images for a tabular dataset '{ds_name}'. "
        f"Sample structured columns (no target shown): {json.dumps(sample_preview[:5], default=str)[:600]}. "
        "Propose exactly 3 concise visual attributes observable strictly from each product/object photo that complement tabular metadata. "
        "Return ONLY a JSON object mapping each attribute name (snake_case) to its allowed type: "
        'either a list of 3-5 short enum strings or "score_1_to_5". Example: '
        '{"visual_complexity": "score_1_to_5", "background_type": ["studio", "outdoor", "cluttered", "unknown"], "item_count_est": "score_1_to_5"}.'
    )
    im0, _ = _open_rgb_safe(img_tr_paths[0], 224)
    raw_schema = _vlm_generate_json(vlm_model, vlm_proc, im0, schema_prompt, max_new_tokens=180)
    parsed_schema = _parse_json_obj(raw_schema)

    # Validate clean 3-4 field schema with robust domain-agnostic fallback
    schema_fields: list[dict[str, Any]] = []
    for k, v in list(parsed_schema.items())[:4]:
        clean_k = re.sub(r"[^a-z0-9_]", "_", str(k).lower()).strip("_")[:28]
        if not clean_k:
            continue
        if isinstance(v, list) and 2 <= len(v) <= 8:
            schema_fields.append({"name": clean_k, "type": "enum", "values": [str(x).lower() for x in v]})
        else:
            schema_fields.append({"name": clean_k, "type": "numeric_1_5"})

    if len(schema_fields) < 3:
        schema_fields = [
            {"name": "visual_richness", "type": "numeric_1_5"},
            {"name": "foreground_coverage", "type": "numeric_1_5"},
            {"name": "photo_quality", "type": "numeric_1_5"},
            {"name": "scene_style", "type": "enum", "values": ["studio", "natural", "retail", "other"]},
        ]

    schema_desc = ", ".join(
        f'"{f["name"]}": ' + (json.dumps(f["values"]) if f["type"] == "enum" else "integer 1..5")
        for f in schema_fields
    )
    row_prompt = (
        f"Inspect this photo independently and return ONLY a compact JSON object with keys: {{{schema_desc}}}. "
        "Use null if unreadable. No extra text."
    )

    # Phase 2: Isolated row-by-row deterministic temp=0 extraction with content-hash caching
    VLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = VLM_CACHE_DIR / f"{ds_name}_vlm_cache.json"
    row_cache: dict[str, dict[str, Any]] = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    def _extract_split(paths: list[Path | None], split_tag: str) -> pd.DataFrame:
        rows_out = []
        for idx, p in enumerate(paths):
            key_str = f"{ds_name}|{model_id}|{schema_desc}|{p.name if p else 'none'}|{idx}"
            hkey = hashlib.sha256(key_str.encode()).hexdigest()[:16]
            if hkey in row_cache:
                rec = row_cache[hkey]
            else:
                im, ok = _open_rgb_safe(p, 224)
                if ok:
                    im_small = im.resize((224, 224))
                    raw = _vlm_generate_json(vlm_model, vlm_proc, im_small, row_prompt, max_new_tokens=96)
                    rec = _parse_json_obj(raw)
                else:
                    rec = {}
                row_cache[hkey] = rec
                if (idx + 1) % 100 == 0:
                    print(f"    [{_ts()}] VLM {ds_name} {split_tag}: {idx+1}/{len(paths)}", flush=True)
            row_vals = {}
            for f in schema_fields:
                fn = f["name"]
                val = rec.get(fn)
                if f["type"] == "enum":
                    sval = str(val).strip().lower() if val is not None else "unknown"
                    row_vals[f"vlm_{fn}"] = sval if sval in f["values"] else "other"
                else:
                    try:
                        fv = float(val)
                        row_vals[f"vlm_{fn}"] = float(np.clip(fv, 1.0, 5.0))
                    except Exception:
                        row_vals[f"vlm_{fn}"] = np.nan
            rows_out.append(row_vals)
        cache_file.write_text(json.dumps(row_cache))
        return pd.DataFrame(rows_out)

    df_vlm_tr = _extract_split(img_tr_paths, "train")
    df_vlm_te = _extract_split(img_te_paths, "test")

    # Align categorical dtypes strictly on train
    for f in schema_fields:
        col = f"vlm_{f['name']}"
        if f["type"] == "enum":
            cats = pd.Index(df_vlm_tr[col].astype(str).unique())
            df_vlm_tr[col] = pd.Categorical(df_vlm_tr[col].astype(str), categories=cats)
            df_vlm_te[col] = pd.Categorical(df_vlm_te[col].astype(str), categories=cats)
        else:
            df_vlm_tr[col] = df_vlm_tr[col].astype(np.float32)
            df_vlm_te[col] = df_vlm_te[col].astype(np.float32)

    return df_vlm_tr, df_vlm_te, schema_fields, time.perf_counter() - t0


def _compute_text_clause_occlusion(
    text: str,
    bge_model,
    w_txt: np.ndarray,
) -> list[tuple[str, float]]:
    """Leave-one-clause-out text occlusion ranking causal phrases via BGE + FWL probe."""
    if not text or not text.strip():
        return []
    clauses = [c.strip() for c in re.split(r"[.;,\n|]+", text) if len(c.strip()) >= 4][:10]
    if len(clauses) <= 1:
        return [(text[:90], 1.0)]
    full_emb = bge_model.encode([text[:512]], show_progress_bar=False, normalize_embeddings=True)[0]
    base_score = float(np.dot(full_emb, w_txt))
    deltas = []
    for i, cl in enumerate(clauses):
        reduced = ". ".join(c for j, c in enumerate(clauses) if j != i)
        red_emb = bge_model.encode([reduced[:512]], show_progress_bar=False, normalize_embeddings=True)[0]
        deltas.append((cl[:75], round(base_score - float(np.dot(red_emb, w_txt)), 4)))
    deltas.sort(key=lambda x: -abs(x[1]))
    return deltas[:3]


def _render_forensic_card(
    out_path: Path,
    card_info: dict[str, Any],
    photo: Image.Image,
    saliency_16x16: np.ndarray,
) -> int:
    """Render a crisp dark-slate annotated 4-layer forensic card PNG (< 120 KB)."""
    is_rescue = card_info["kind"] == "rescue"
    accent = "#10B981" if is_rescue else "#F43F5E"
    bg = "#0B1220"
    panel = "#111C33"
    fg = "#F8FAFC"
    muted = "#94A3B8"

    fig = plt.figure(figsize=(10.5, 4.4), dpi=110, facecolor=bg)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.05, 1.55], height_ratios=[1.0, 0.95], wspace=0.18, hspace=0.28, left=0.03, right=0.98, top=0.84, bottom=0.08)

    badge = "RESCUE" if is_rescue else "HONEST FAILURE"
    fig.suptitle(
        f"[{badge}]  {card_info['dataset']}  ·  Test Row #{card_info['test_idx']}  |  {card_info['flip_headline']}",
        color=accent,
        fontsize=11.5,
        fontweight="bold",
        x=0.03,
        y=0.95,
        ha="left",
    )
    fig.text(
        0.03,
        0.885,
        f"Layer 1 Error Flip: {card_info['layer1_summary']}   |   SigLIP z_align: {card_info['z_align_str']}   |   Placeholder s_max: {card_info['s_max']:.3f}",
        color=muted,
        fontsize=8.5,
    )

    # Panel 1: Original Photo
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.set_facecolor(panel)
    ax1.imshow(photo.resize((224, 224)))
    ax1.set_title("Held-Out Photo", color=fg, fontsize=9.5, pad=5)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor(accent)
        sp.set_linewidth(1.5)

    # Panel 2: Layer 4 DINOv2 Probe Patch Saliency Overlay
    ax2 = fig.add_subplot(gs[:, 1])
    ax2.set_facecolor(panel)
    ax2.imshow(photo.resize((224, 224)))
    sal = saliency_16x16.astype(np.float64)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    sal_img = np.asarray(Image.fromarray((sal * 255).astype(np.uint8)).resize((224, 224), resample=Image.BILINEAR)) / 255.0
    ax2.imshow(sal_img, cmap="inferno", alpha=0.52)
    ax2.set_title("Layer 4: DINOv2 Probe Saliency <w, h_p>", color=fg, fontsize=9.5, pad=5)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#38BDF8")
        sp.set_linewidth(1.2)

    # Panel 3 (top right): Layer 2 Grouped Modality Attribution
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(panel)
    attrib = card_info["layer2_modality_attribution"]
    names = list(attrib.keys())
    vals = [attrib[k] for k in names]
    colors = ["#10B981" if v >= 0 else "#F43F5E" for v in vals]
    y_pos = np.arange(len(names))
    ax3.barh(y_pos, vals, color=colors, height=0.62)
    ax3.axvline(0.0, color=muted, lw=0.8, ls="--")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(names, color=fg, fontsize=8)
    ax3.invert_yaxis()
    ax3.set_title("Layer 2: Grouped Modality Attribution (+ helps)", color=fg, fontsize=9, pad=4)
    ax3.tick_params(axis="x", colors=muted, labelsize=7.5)
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax3.spines[sp].set_color("#334155")

    # Panel 4 (bottom right): Layer 3 Retrieval Shift + Layer 4 Text Occlusion / VLM Note
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.set_facecolor(panel)
    ax4.set_xticks([])
    ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_edgecolor("#334155")
    lines = [
        f"Layer 3 Retrieval Shift (Top-3 Train Neighbors):",
        f"  L0 (Tab):  {card_info['layer3_l0_neighbors']}",
        f"  L5 (MM):   {card_info['layer3_l5_neighbors']}",
        f"Layer 4 Causal Phrase / Visual Note:",
        f"  {card_info['layer4_note']}",
    ]
    ax4.text(0.03, 0.92, "\n".join(lines), color=fg, fontsize=7.8, va="top", family="monospace", linespacing=1.42)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Save quantized 256-color palette PNG to guarantee crisp readability at < 100 KB!
    tmp_raw = out_path.with_suffix(".raw.png")
    fig.savefig(tmp_raw, dpi=110, facecolor=bg)
    plt.close(fig)
    with Image.open(tmp_raw) as im_c:
        im_q = im_c.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        im_q.save(out_path, format="PNG", optimize=True)
    tmp_raw.unlink(missing_ok=True)
    return int(out_path.stat().st_size)


def main() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[{_ts()}] Stage 1B START | CUDA={torch.cuda.is_available()} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

    # Load open-license vision + text encoders once
    print(f"[{_ts()}] Loading DINOv2-with-registers-base, SigLIP-base-patch16-224, and BGE-small...", flush=True)
    dino_id = "facebook/dinov2-with-registers-base"
    dino_proc = AutoImageProcessor.from_pretrained(dino_id)
    dino_model = AutoModel.from_pretrained(dino_id, torch_dtype=torch.float16).to("cuda").eval()

    siglip_id = "google/siglip-base-patch16-224"
    siglip_proc = AutoProcessor.from_pretrained(siglip_id)
    siglip_model = AutoModel.from_pretrained(siglip_id, torch_dtype=torch.float16).to("cuda").eval()

    bge_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")

    ds_cache: dict[str, Any] = {}
    complementarity_results: list[dict[str, Any]] = []

    core_map = {d.id.name: d for d in multabench.list_datasets(tier="core")}

    for ds_name in RAW_IMAGE_5:
        t_ds = time.perf_counter()
        info = core_map[ds_name]
        modality = info.modality.value
        task_enum = info.task
        task_str = task_enum.name.lower()
        print(f"[{_ts()}] === Raw-Image Dataset: {ds_name} ({modality}, {task_str}) ===", flush=True)

        sp = multabench.load_split(info.id, fold=0, size=Size.TEN_K, with_image_files=True)
        y_tr_raw, y_te_raw = np.asarray(sp.y_train), np.asarray(sp.y_test)
        if task_enum == SupervisedTask.REGRESSION:
            y_tr, y_te = y_tr_raw.astype(np.float64), y_te_raw.astype(np.float64)
            class_names = None
        else:
            uniq_tr = sorted(pd.unique(pd.Series(y_tr_raw).dropna()).tolist(), key=lambda x: str(x))
            c_map = {v: i for i, v in enumerate(uniq_tr)}
            y_tr = np.array([c_map[v] for v in y_tr_raw], dtype=np.int64)
            y_te = np.array([c_map.get(v, 0) for v in y_te_raw], dtype=np.int64)
            class_names = [str(v) for v in uniq_tr]

        df_tab_tr, df_tab_te, X_num_tr, X_num_te, cat_cols, text_cols = _prep_tab_and_text(
            sp.x_train, sp.x_test, sp.image_column, modality
        )
        img_tr_paths = _resolve_image_paths(sp.x_train, sp.image_column, sp.image_folder)
        img_te_paths = _resolve_image_paths(sp.x_test, sp.image_column, sp.image_folder)
        raw_texts_tr = sp.x_train[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist() if text_cols else None
        raw_texts_te = sp.x_test[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist() if text_cols else None

        E_dino_tr, dino_rps_tr = _extract_dinov2(img_tr_paths, dino_model, dino_proc)
        E_dino_te, dino_rps_te = _extract_dinov2(img_te_paths, dino_model, dino_proc)
        E_sig_img_tr, E_sig_txt_tr, sig_rps_tr = _extract_siglip(img_tr_paths, raw_texts_tr, siglip_model, siglip_proc)
        E_sig_img_te, E_sig_txt_te, sig_rps_te = _extract_siglip(img_te_paths, raw_texts_te, siglip_model, siglip_proc)

        E_bge_tr = E_bge_te = None
        if raw_texts_tr is not None:
            E_bge_tr = bge_model.encode(raw_texts_tr, batch_size=256, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
            E_bge_te = bge_model.encode(raw_texts_te, batch_size=256, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)

        # Evaluate L0, DINOv2-only, SigLIP-only, and Dual (DINOv2 + SigLIP + Cross-Modal) on TabPFN-3.5-Fast
        pred_l0 = _fit_predict_tabpfn35(df_tab_tr, y_tr, df_tab_te, task_enum, cat_cols)
        sc_l0 = mb_score(task_enum, y_te, pred_l0)

        mm_dino_tr, mm_dino_te, _ = _build_orthomm_blocks(
            X_num_tr, X_num_te, y_tr, task_str, E_dino_tr, E_dino_te, None, None, None, None, E_bge_tr, E_bge_te, raw_texts_tr, raw_texts_te, mode_tag="dino"
        )
        pred_dino = _fit_predict_tabpfn35(_append_df(df_tab_tr, mm_dino_tr, "dino"), y_tr, _append_df(df_tab_te, mm_dino_te, "dino"), task_enum, cat_cols)
        sc_dino = mb_score(task_enum, y_te, pred_dino)

        mm_sig_tr, mm_sig_te, _ = _build_orthomm_blocks(
            X_num_tr, X_num_te, y_tr, task_str, None, None, E_sig_img_tr, E_sig_img_te, E_sig_txt_tr, E_sig_txt_te, E_bge_tr, E_bge_te, raw_texts_tr, raw_texts_te, mode_tag="siglip"
        )
        pred_sig = _fit_predict_tabpfn35(_append_df(df_tab_tr, mm_sig_tr, "sig"), y_tr, _append_df(df_tab_te, mm_sig_te, "sig"), task_enum, cat_cols)
        sc_sig = mb_score(task_enum, y_te, pred_sig)

        mm_dual_tr, mm_dual_te, dual_info = _build_orthomm_blocks(
            X_num_tr, X_num_te, y_tr, task_str, E_dino_tr, E_dino_te, E_sig_img_tr, E_sig_img_te, E_sig_txt_tr, E_sig_txt_te, E_bge_tr, E_bge_te, raw_texts_tr, raw_texts_te, mode_tag="dual"
        )
        df_dual_tr = _append_df(df_tab_tr, mm_dual_tr, "dual")
        df_dual_te = _append_df(df_tab_te, mm_dual_te, "dual")
        pred_dual = _fit_predict_tabpfn35(df_dual_tr, y_tr, df_dual_te, task_enum, cat_cols)
        sc_dual = mb_score(task_enum, y_te, pred_dual)

        # Export L5-Dual bundle for Stage 1C TabPFN-4
        b_dual_dir = BUNDLE_DIR / ds_name / "f0_L5_dual"
        b_dual_dir.mkdir(parents=True, exist_ok=True)
        df_dual_tr.to_parquet(b_dual_dir / "X_train.parquet", index=False)
        df_dual_te.to_parquet(b_dual_dir / "X_test.parquet", index=False)
        np.savez_compressed(b_dual_dir / "targets.npz", y_train=y_tr, y_test=y_te)
        (b_dual_dir / "meta.json").write_text(json.dumps({
            "id": ds_name, "arm": "L5_dual", "fold": 0, "modality": modality, "task": task_str,
            "cat_cols": cat_cols, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
            "gate": dual_info["gate"],
        }, indent=2))

        comp_row = {
            "id": ds_name,
            "modality": modality,
            "task": task_str,
            "metric": sc_l0.metric,
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "dino_rows_per_sec": round(float(dino_rps_tr), 1),
            "siglip_rows_per_sec": round(float(sig_rps_tr), 1),
            "L0_score": round(float(sc_l0.test_score), 5),
            "DINOv2_score": round(float(sc_dino.test_score), 5),
            "SigLIP_score": round(float(sc_sig.test_score), 5),
            "L5_Dual_score": round(float(sc_dual.test_score), 5),
            "L0_err": round(float(sc_l0.test_error), 5),
            "DINOv2_err": round(float(sc_dino.test_error), 5),
            "SigLIP_err": round(float(sc_sig.test_error), 5),
            "L5_Dual_err": round(float(sc_dual.test_error), 5),
            "placeholder_frac": dual_info["placeholder"]["placeholder_frac"],
            "wall_sec": round(time.perf_counter() - t_ds, 1),
        }
        complementarity_results.append(comp_row)
        print(
            f"  [{_ts()}] {ds_name}: L0={sc_l0.test_score:.4f} | DINO={sc_dino.test_score:.4f} | "
            f"SigLIP={sc_sig.test_score:.4f} | Dual={sc_dual.test_score:.4f} "
            f"(DINO={dino_rps_tr:.0f} r/s, SigLIP={sig_rps_tr:.0f} r/s)",
            flush=True,
        )

        # Fit train-only DINOv2 probe vector w_dino for Layer 4 patch saliency back-projection
        dino_r2_tr, _, _ = _r2_remove_mean_bias(E_dino_tr, E_dino_te)
        y_probe = y_tr.astype(np.float64) if task_enum == SupervisedTask.REGRESSION else (y_tr == int(np.median(y_tr))).astype(np.float64)
        ridge_dino = RidgeCV(alphas=RIDGE_ALPHAS).fit(dino_r2_tr, y_probe)
        w_dino = ridge_dino.coef_.ravel().astype(np.float64)

        w_txt = None
        if E_bge_tr is not None:
            w_txt = RidgeCV(alphas=RIDGE_ALPHAS).fit(E_bge_tr, y_probe).coef_.ravel().astype(np.float64)

        ds_cache[ds_name] = {
            "task_enum": task_enum,
            "task_str": task_str,
            "class_names": class_names,
            "df_tab_tr": df_tab_tr,
            "df_tab_te": df_tab_te,
            "X_num_tr": X_num_tr,
            "X_num_te": X_num_te,
            "cat_cols": cat_cols,
            "x_tr_raw": sp.x_train,
            "x_te_raw": sp.x_test,
            "struct_cols": [c for c in df_tab_tr.columns if c != "_const_0"],
            "img_tr_paths": img_tr_paths,
            "img_te_paths": img_te_paths,
            "raw_texts_te": raw_texts_te,
            "y_tr": y_tr,
            "y_te": y_te,
            "mm_dual_tr": mm_dual_tr,
            "mm_dual_te": mm_dual_te,
            "df_dual_tr": df_dual_tr,
            "df_dual_te": df_dual_te,
            "dual_info": dual_info,
            "pred_l0": pred_l0,
            "pred_dual": pred_dual,
            "w_dino": w_dino,
            "w_txt": w_txt,
        }

    # Layer 4 saliency patch extraction BEFORE unloading DINOv2 to free VRAM for VLM!
    print(f"[{_ts()}] Triaging 10 held-out forensic rows (6 rescues + 4 honest failures) and extracting DINOv2 patch maps...", flush=True)
    # Allocation: 2 cards per dataset across 5 datasets = 10 cards (6 rescues + 4 honest failures!)
    card_plan = [
        ("MUL_IMAGE_PETFINDER", "rescue", 0),
        ("MUL_IMAGE_PETFINDER", "failure", 0),
        ("MUL_IMAGE_FLOWER_BOUQUETS", "rescue", 0),
        ("MUL_IMAGE_FLOWER_BOUQUETS", "failure", 0),
        ("REG_IMAGE_KHAADI_CLOTHES", "rescue", 0),
        ("REG_IMAGE_KHAADI_CLOTHES", "failure", 0),
        ("REG_IMAGE_MANGO_MASS", "rescue", 0),
        ("REG_IMAGE_MANGO_MASS", "rescue", 1),
        ("REG_IMAGE_AMAZON_BEST_SELLER", "rescue", 0),
        ("REG_IMAGE_AMAZON_BEST_SELLER", "failure", 0),
    ]

    triaged_cards: list[dict[str, Any]] = []
    for card_num, (ds_name, kind, rank_i) in enumerate(card_plan, start=1):
        c = ds_cache[ds_name]
        y_te = c["y_te"]
        p0, p5 = c["pred_l0"], c["pred_dual"]
        if c["task_enum"] == SupervisedTask.REGRESSION:
            e0 = np.abs(y_te - p0)
            e5 = np.abs(y_te - p5)
            delta = e0 - e5  # positive = L5 rescue, negative = L5 failure
        else:
            p0_y = np.clip(p0[np.arange(len(y_te)), y_te], 1e-6, 1.0)
            p5_y = np.clip(p5[np.arange(len(y_te)), y_te], 1e-6, 1.0)
            delta = np.log(p5_y / p0_y)  # positive = L5 rescue, negative = L5 failure

        # Prefer rows whose image actually exists on disk
        valid_te = [i for i, p in enumerate(c["img_te_paths"]) if p is not None and p.exists()]
        order = sorted(valid_te, key=lambda i: (-delta[i] if kind == "rescue" else delta[i]))
        t_idx = int(order[min(rank_i, len(order) - 1)])

        # Layer 4 pixel saliency via DINOv2 last-block 16x16 patches
        photo, patches = _extract_dinov2_patches(c["img_te_paths"][t_idx], dino_model, dino_proc)
        sal_vec = patches @ c["w_dino"]
        grid_side = int(round(np.sqrt(len(sal_vec))))
        sal_map = sal_vec[: grid_side * grid_side].reshape(grid_side, grid_side)

        # Layer 4 text occlusion
        clause_note = "Image-only table (visual DINOv2+SigLIP cue drives flip)"
        if c["raw_texts_te"] is not None and c["w_txt"] is not None:
            occl = _compute_text_clause_occlusion(c["raw_texts_te"][t_idx], bge_model, c["w_txt"])
            if occl:
                top_cl, top_d = occl[0]
                clause_note = f'Top phrase: "{top_cl[:62]}" (d={top_d:+.3f})'

        # Layer 3 retrieval shift (top-3 nearest train rows in L0 vs L5-Dual)
        if c["X_num_tr"].shape[1] > 0:
            sc_l0_n = StandardScaler()
            X0_tr = np.nan_to_num(sc_l0_n.fit_transform(np.nan_to_num(c["X_num_tr"], nan=0.0)))
            X0_te = np.nan_to_num(sc_l0_n.transform(np.nan_to_num(c["X_num_te"][t_idx : t_idx + 1], nan=0.0)))
            d0 = np.linalg.norm(X0_tr - X0_te, axis=1)
            nn0 = np.argsort(d0)[:3]
            l0_nn_str = ", ".join(f"y={c['y_tr'][i]:.1f}" if c["task_enum"] == SupervisedTask.REGRESSION else f"c={c['y_tr'][i]}" for i in nn0)
        else:
            l0_nn_str = "no structured cols"

        sc_l5_n = StandardScaler()
        X5_tr = np.nan_to_num(sc_l5_n.fit_transform(c["mm_dual_tr"]))
        X5_te = np.nan_to_num(sc_l5_n.transform(c["mm_dual_te"][t_idx : t_idx + 1]))
        d5 = np.linalg.norm(X5_tr - X5_te, axis=1)
        nn5 = np.argsort(d5)[:3]
        l5_nn_str = ", ".join(f"y={c['y_tr'][i]:.1f}" if c["task_enum"] == SupervisedTask.REGRESSION else f"c={c['y_tr'][i]}" for i in nn5)

        # Layer 2 grouped modality attribution (leave-one-block-out on TabPFN-3.5-Fast)
        col_slices = c["dual_info"]["col_slices"]
        p_full_row = p5[t_idx]
        attrib: dict[str, float] = {}
        # Tabular drop attribution = full vs mm-only
        mm_only_tr = pd.DataFrame(c["mm_dual_tr"], columns=[f"dual_{i}" for i in range(c["mm_dual_tr"].shape[1])])
        mm_only_te = pd.DataFrame(c["mm_dual_te"][t_idx : t_idx + 1], columns=mm_only_tr.columns)
        p_no_tab = _fit_predict_tabpfn35(mm_only_tr, c["y_tr"], mm_only_te, c["task_enum"], [])[0]

        def _row_benefit(p_with, p_without) -> float:
            if c["task_enum"] == SupervisedTask.REGRESSION:
                return float(abs(y_te[t_idx] - p_without) - abs(y_te[t_idx] - p_with))
            pw = float(np.clip(p_with[y_te[t_idx]], 1e-6, 1.0))
            po = float(np.clip(p_without[y_te[t_idx]], 1e-6, 1.0))
            return float(np.log(pw / po))

        attrib["Tabular"] = round(_row_benefit(p_full_row, p_no_tab), 4)
        for bname, (s_i, e_i) in col_slices.items():
            if bname == "RoFE-PCA":
                continue
            drop_cols = [f"dual_{j}" for j in range(s_i, e_i)]
            sub_tr = c["df_dual_tr"].drop(columns=drop_cols, errors="ignore")
            sub_te = c["df_dual_te"].iloc[t_idx : t_idx + 1].drop(columns=drop_cols, errors="ignore")
            p_wo = _fit_predict_tabpfn35(sub_tr, c["y_tr"], sub_te, c["task_enum"], c["cat_cols"])[0]
            attrib[bname] = round(_row_benefit(p_full_row, p_wo), 4)

        if c["task_enum"] == SupervisedTask.REGRESSION:
            flip_headline = f"True={y_te[t_idx]:.1f} | L0={p0[t_idx]:.1f} -> L5={p5[t_idx]:.1f}"
            l1_summary = f"|err| {abs(y_te[t_idx]-p0[t_idx]):.2f} -> {abs(y_te[t_idx]-p5[t_idx]):.2f} (delta={delta[t_idx]:+.2f})"
        else:
            p0_t = float(p0[t_idx, y_te[t_idx]])
            p5_t = float(p5[t_idx, y_te[t_idx]])
            flip_headline = f"True=c{y_te[t_idx]} | p(y) {p0_t:.2f} -> {p5_t:.2f}"
            l1_summary = f"log(p5/p0)={delta[t_idx]:+.3f} (pred {int(np.argmax(p0[t_idx]))} -> {int(np.argmax(p5[t_idx]))})"

        z_al = c["dual_info"]["z_align_te"]
        z_align_str = f"{float(z_al[t_idx]):+.2f}" if z_al is not None else "n/a (image-only)"
        s_max_val = float(c["dual_info"]["knn_te_full"][t_idx, -3]) if c["dual_info"]["knn_te_full"].shape[1] >= 3 else 0.0

        card_fname = f"card_{card_num:02d}_{kind}_{ds_name.lower()}_r{t_idx}.png"
        card_info = {
            "card_id": card_num,
            "filename": card_fname,
            "kind": kind,
            "dataset": ds_name,
            "test_idx": t_idx,
            "delta_i": round(float(delta[t_idx]), 4),
            "flip_headline": flip_headline,
            "layer1_summary": l1_summary,
            "layer2_modality_attribution": attrib,
            "layer3_l0_neighbors": l0_nn_str,
            "layer3_l5_neighbors": l5_nn_str,
            "layer4_note": clause_note,
            "z_align_str": z_align_str,
            "s_max": round(s_max_val, 4),
        }
        sz = _render_forensic_card(CARDS_DIR / card_fname, card_info, photo, sal_map)
        card_info["png_bytes"] = sz
        triaged_cards.append(card_info)
        print(f"  [{_ts()}] Card {card_num:02d}/10 saved: {card_fname} ({sz/1024:.1f} KB, delta={delta[t_idx]:+.3f})", flush=True)

    # Free vision encoders cleanly before loading 4B VLM on T4 (16 GB VRAM)
    del dino_model, siglip_model, bge_model
    gc.collect()
    torch.cuda.empty_cache()

    # Part 2: Rung L6 — Zero-Shot Open-Weight VLM Structured Attributes on 3 compact datasets
    vlm_results: list[dict[str, Any]] = []
    vlm_id, vlm_model, vlm_proc = _load_open_vlm()
    if vlm_model is not None:
        for ds_name in ("REG_IMAGE_KHAADI_CLOTHES", "REG_IMAGE_MANGO_MASS", "MUL_IMAGE_FLOWER_BOUQUETS"):
            c = ds_cache[ds_name]
            print(f"[{_ts()}] === Rung L6 VLM Extraction: {ds_name} ({len(c['y_tr'])+len(c['y_te'])} rows) ===", flush=True)
            df_vlm_tr, df_vlm_te, schema_fields, vlm_sec = _run_l6_vlm_for_dataset(
                ds_name, vlm_id, vlm_model, vlm_proc, c["x_tr_raw"], c["x_te_raw"], c["img_tr_paths"], c["img_te_paths"], c["struct_cols"]
            )
            df_l6_tr = pd.concat([c["df_dual_tr"].reset_index(drop=True), df_vlm_tr.reset_index(drop=True)], axis=1)
            df_l6_te = pd.concat([c["df_dual_te"].reset_index(drop=True), df_vlm_te.reset_index(drop=True)], axis=1)
            vlm_cats = [f"vlm_{f['name']}" for f in schema_fields if f["type"] == "enum"]
            all_cats = c["cat_cols"] + vlm_cats

            # Move VLM off GPU temporarily? Or run TabPFN-3.5-Fast right after unloading VLM!
            # Store L6 frames for batch evaluation right after VLM finishes all 3 datasets (keeps T4 VRAM safe!)
            b_l6_dir = BUNDLE_DIR / ds_name / "f0_L6_vlm"
            b_l6_dir.mkdir(parents=True, exist_ok=True)
            df_l6_tr.to_parquet(b_l6_dir / "X_train.parquet", index=False)
            df_l6_te.to_parquet(b_l6_dir / "X_test.parquet", index=False)
            np.savez_compressed(b_l6_dir / "targets.npz", y_train=c["y_tr"], y_test=c["y_te"])
            (b_l6_dir / "meta.json").write_text(json.dumps({
                "id": ds_name, "arm": "L6_vlm", "fold": 0, "modality": core_map[ds_name].modality.value,
                "task": c["task_str"], "cat_cols": all_cats, "n_train": int(len(c["y_tr"])), "n_test": int(len(c["y_te"])),
                "vlm_model": vlm_id, "vlm_schema": schema_fields,
            }, indent=2))
            c["df_l6_tr"] = df_l6_tr
            c["df_l6_te"] = df_l6_te
            c["l6_cats"] = all_cats
            c["vlm_schema"] = schema_fields
            c["vlm_sec"] = vlm_sec

        del vlm_model, vlm_proc
        gc.collect()
        torch.cuda.empty_cache()

        for ds_name in ("REG_IMAGE_KHAADI_CLOTHES", "REG_IMAGE_MANGO_MASS", "MUL_IMAGE_FLOWER_BOUQUETS"):
            c = ds_cache[ds_name]
            pred_l6 = _fit_predict_tabpfn35(c["df_l6_tr"], c["y_tr"], c["df_l6_te"], c["task_enum"], c["l6_cats"])
            sc_l5 = mb_score(c["task_enum"], c["y_te"], c["pred_dual"])
            sc_l6 = mb_score(c["task_enum"], c["y_te"], pred_l6)
            vlm_results.append({
                "id": ds_name,
                "vlm_model": vlm_id,
                "n_rows_extracted": int(len(c["y_tr"]) + len(c["y_te"])),
                "extract_sec": round(float(c["vlm_sec"]), 1),
                "schema": c["vlm_schema"],
                "metric": sc_l5.metric,
                "L5_Dual_score": round(float(sc_l5.test_score), 5),
                "L6_VLM_score": round(float(sc_l6.test_score), 5),
                "delta_L6_minus_L5": round(float(sc_l6.test_score - sc_l5.test_score), 5),
            })
            print(f"  [{_ts()}] L6 VLM {ds_name}: L5_Dual={sc_l5.test_score:.4f} -> L6={sc_l6.test_score:.4f} ({c['vlm_sec']:.1f}s)", flush=True)

    summary = {
        "encoders": {
            "dinov2": dino_id,
            "siglip": siglip_id,
            "text": "BAAI/bge-small-en-v1.5",
            "vlm": vlm_id,
        },
        "api_tokens_spent": 0,
        "dual_vision_complementarity_5": complementarity_results,
        "vlm_l6_compact_3": vlm_results,
        "forensic_cards_10": triaged_cards,
        "total_wall_sec": round(time.perf_counter() - t_all, 1),
    }
    (OUT_DIR / "phase1_visual_forensics.json").write_text(json.dumps(summary, indent=2))
    print(f"[{_ts()}] Stage 1B COMPLETE in {summary['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
