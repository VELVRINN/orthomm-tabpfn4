"""Phase 0 Benchmark Manifest & Zero-Cost TabPFN-4 API Preflight Audit (0 paid tokens).

Generates:
  - results/data_manifest/multabench_core40_manifest.json
  - results/data_manifest/strable_12_manifest.json
  - results/eval/phase0_token_preflight.json

Strictly downloads ONLY tiny metadata/README files (< 200 KB) for MulTaBench Core-40
and compact (< 4 MB) candidate tables for STRABLE-12 into gitignored caches.
Calls ONLY read-only get_api_usage() and zero-cost estimate_cost(model_version="v4", n_estimators=4).
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import multabench
import numpy as np
import pandas as pd
import strable
import tabpfn_client
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download
from multabench.benchmark.metrics import METRICS
from multabench.datasets.all_datasets import MULTABENCH_SOURCES

from orthomm.budget_gate import classify_text_column_regime, compute_adaptive_budget

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "results" / "data_manifest"
EVAL_DIR = ROOT / "results" / "eval"
MB_CACHE = ROOT / "data" / "hf_cache"
ST_CACHE = ROOT / "data" / "strable_cache"

TARGET_RAW_IMAGE_FORENSIC_IDS = [
    "REG_IMAGE_KHAADI_CLOTHES",
    "REG_IMAGE_MANGO_MASS",
    "MUL_IMAGE_FLOWER_BOUQUETS",
    "REG_IMAGE_AMAZON_BEST_SELLER",
    "MUL_IMAGE_PETFINDER",
]


def _parse_readme_columns(readme_text: str, target_col: str, image_col: str | None) -> dict[str, Any]:
    """Parse MulTaBench README.md '| Column | Type |' table cleanly."""
    cols: list[tuple[str, str]] = []
    in_table = False
    for line in readme_text.splitlines():
        s = line.strip()
        if s.startswith("| Column") and "Type" in s:
            in_table = True
            continue
        if in_table:
            if s.startswith("|---"):
                continue
            if not s.startswith("|"):
                break
            parts = [p.strip() for p in s.strip("|").split("|")]
            if len(parts) >= 2:
                cols.append((parts[0], parts[1].lower()))

    n_struct = 0
    n_text = 0
    n_img = 0
    col_types: dict[str, str] = {}
    for col, ctype in cols:
        if col == target_col:
            continue
        col_types[col] = ctype
        if "image" in ctype or (image_col and col == image_col):
            n_img += 1
        elif "string" in ctype or "text" in ctype:
            n_text += 1
        else:
            n_struct += 1

    return {
        "n_struct": n_struct,
        "n_text": n_text,
        "n_img": n_img,
        "col_types": col_types,
    }


def _parse_usage_int(usage_str: str) -> int:
    m = re.search(r"used\s+(\d+)\s+of", str(usage_str))
    return int(m.group(1)) if m else -1


def build_multabench_core40_manifest() -> dict[str, Any]:
    """Audit all 40 MulTaBench Core datasets via tiny metadata.json + README.md + published leaderboard."""
    os.environ["HF_HUB_CACHE"] = str(MB_CACHE)
    MB_CACHE.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    core = multabench.list_datasets(tier="core")
    pub = multabench.load_published_results()
    pub10 = pub[pub["size"] == "10k"]

    datasets_out: list[dict[str, Any]] = []
    for d in core:
        ds_name = d.id.name
        ds_val = d.id.value
        hf_repo = d.hf_repo
        modality = d.modality.value
        task_name = d.task.name.lower()
        metric = METRICS[d.task]

        meta_path = hf_hub_download(hf_repo, "metadata.json", repo_type="dataset", cache_dir=str(MB_CACHE))
        rm_path = hf_hub_download(hf_repo, "README.md", repo_type="dataset", cache_dir=str(MB_CACHE))
        meta = json.loads(Path(meta_path).read_text())
        rm_text = Path(rm_path).read_text()

        info = api.repo_info(hf_repo, repo_type="dataset", files_metadata=True)
        pq_bytes = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".parquet"))
        img_bytes = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".zip"))

        col_info = _parse_readme_columns(rm_text, target_col=str(meta.get("target", "")), image_col=meta.get("image_col"))

        # Exact Size.TEN_K train/test counts from official published leaderboard (fold 0)
        sub_pub = pub10[pub10["dataset"] == ds_name]
        if len(sub_pub) == 0:
            sub_pub = pub10[pub10["dataset"] == ds_val]
        if len(sub_pub) > 0:
            n_train_10k = int(sub_pub["n_train"].dropna().iloc[0])
            n_test_10k = int(sub_pub["n_test"].dropna().iloc[0])
        else:
            n_raw = int(meta["num_rows"])
            n_cap = min(n_raw, 10000)
            n_train_10k = int(round(n_cap * 2 / 3))
            n_test_10k = n_cap - n_train_10k

        n_classes = int(meta.get("num_classes", 2 if task_name == "binary" else 1))
        if task_name == "regression":
            n_classes = 1
        elif task_name == "binary":
            n_classes = 2

        n_struct = col_info["n_struct"]
        n_text = col_info["n_text"]
        n_img = col_info["n_img"]
        # Sanity fallback if README had no image marker
        if modality in ("image", "image-text") and n_img == 0 and meta.get("image_col"):
            n_img = 1
        if modality in ("text", "image-text") and n_text == 0:
            n_text = max(1, int(meta.get("num_features", 1)) - n_struct - n_img)

        budget = compute_adaptive_budget(n_train=n_train_10k, p_tab=n_struct, task=task_name, n_classes=n_classes)
        src_url = str(MULTABENCH_SOURCES.get(d.id, ""))

        # Extract official TabPFN-4 published baseline scores if available
        tp4 = sub_pub[sub_pub["model"] == "TabPFN-4"]
        pub_tp4_summary: dict[str, float] = {}
        if len(tp4) > 0:
            for enc_label, grp in tp4.groupby("encoding", dropna=False):
                vals = grp["test_score"].dropna()
                if len(vals) > 0:
                    pub_tp4_summary[str(enc_label)] = round(float(vals.mean()), 5)

        datasets_out.append(
            {
                "id": ds_name,
                "slug": ds_val,
                "hf_repo": hf_repo,
                "modality": modality,
                "task": task_name,
                "n_classes": n_classes,
                "metric": metric,
                "target": meta.get("target"),
                "image_col": meta.get("image_col"),
                "n_rows_raw": int(meta["num_rows"]),
                "n_train_10k": n_train_10k,
                "n_test_10k": n_test_10k,
                "n_struct": n_struct,
                "n_text": n_text,
                "n_img": n_img,
                "num_features_meta": int(meta.get("num_features", n_struct + n_text + n_img)),
                "adaptive_budget": budget,
                "parquet_mb": round(pq_bytes / 1e6, 3),
                "image_zip_mb": round(img_bytes / 1e6, 2),
                "source_url": src_url,
                "published_tabpfn4_scores": pub_tp4_summary,
            }
        )

    forensic_5 = [d for d in datasets_out if d["id"] in TARGET_RAW_IMAGE_FORENSIC_IDS]
    forensic_5.sort(key=lambda r: TARGET_RAW_IMAGE_FORENSIC_IDS.index(r["id"]))
    backup_csgo = next((d for d in datasets_out if d["id"] == "MUL_IMAGE_CSGO_SKIN_PRICE"), None)

    manifest = {
        "multabench_version": multabench.__version__ if hasattr(multabench, "__version__") else "0.2.4",
        "size": "10k",
        "splits_total": int(multabench.SPLITS),
        "folds": int(multabench.FOLDS),
        "repeats": int(multabench.REPEATS),
        "n_datasets": len(datasets_out),
        "modality_counts": {m: sum(1 for d in datasets_out if d["modality"] == m) for m in ("text", "image", "image-text")},
        "task_counts": {t: sum(1 for d in datasets_out if d["task"] == t) for t in ("binary", "multiclass", "regression")},
        "max_n_classes": max(d["n_classes"] for d in datasets_out),
        "datasets": datasets_out,
        "raw_image_forensics_5": [
            {
                "id": d["id"],
                "modality": d["modality"],
                "task": d["task"],
                "n_classes": d["n_classes"],
                "n_rows_raw": d["n_rows_raw"],
                "n_train_10k": d["n_train_10k"],
                "n_test_10k": d["n_test_10k"],
                "image_zip_mb": d["image_zip_mb"],
                "source_url": d["source_url"],
                "license_note": "Third-party benchmark dataset via MulTaBench/Kaggle; fetch at runtime on Kaggle Cloud only, never redistribute raw image zips in git.",
            }
            for d in forensic_5
        ],
        "raw_image_compact_backup": {
            "id": backup_csgo["id"],
            "image_zip_mb": backup_csgo["image_zip_mb"],
            "source_url": backup_csgo["source_url"],
        }
        if backup_csgo
        else None,
    }
    return manifest


def build_strable_12_manifest() -> dict[str, Any]:
    """Profile compact <= 15k STRABLE tables and select 6 Short-String/Code + 6 Free-Text tables."""
    os.environ["HF_HUB_CACHE"] = str(ST_CACHE)
    ST_CACHE.mkdir(parents=True, exist_ok=True)
    m = json.loads((strable.datasets.FOLDS_DIR / "manifest.json").read_text())
    api = HfApi()
    sinfo = api.repo_info(strable.datasets.HF_DATASET, revision=strable.datasets.HF_REVISION, repo_type="dataset", files_metadata=True)
    sz_map = {s.rfilename: (s.size or 0) for s in sinfo.siblings}

    # Build a compact candidate pool spanning small short-string tables AND medium free-text tables (all <= 15k rows, <= 5 MB parquet)
    all_small = []
    for tbl, info in m["tables"].items():
        if info["n_rows"] <= 15000:
            pq_kb = sz_map.get(f"{tbl}/data.parquet", 0) / 1024.0
            if pq_kb <= 5000.0:
                all_small.append((tbl, info["task"], int(info["n_rows"]), pq_kb, info["test_rows_per_outer_fold"]))

    # Prioritize diverse candidates: ~12 smallest + ~18 larger parquet (more likely to contain rich free text)
    all_small.sort(key=lambda x: x[3])
    probe_pool = all_small[:14] + all_small[-22:]
    seen: set[str] = set()
    profiled: list[dict[str, Any]] = []

    for tbl, task_name, n_rows, pq_kb, test_folds in probe_pool:
        if tbl in seen:
            continue
        seen.add(tbl)
        df, y, task_loaded = strable.load_table(tbl)
        prof = strable.profile(df)
        mix = {str(k): round(float(v), 4) for k, v in prof.mix.items()}
        str_cols = list(prof.columns.index)
        n_string = len(str_cols)
        n_struct = int(df.shape[1] - n_string)
        n_classes = int(len(np.unique(y[~pd.isna(y)]))) if task_loaded != "regression" else 1

        # Stage 1 text regime check across concatenated string columns
        sample_texts = df[str_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist() if str_cols else []
        s1 = classify_text_column_regime(sample_texts) if sample_texts else {"regime": "empty", "median_words": 0.0, "median_chars": 0.0}

        n_test_f0 = int(test_folds[0])
        n_train_f0 = int(n_rows - n_test_f0)
        budget = compute_adaptive_budget(n_train=n_train_f0, p_tab=n_struct, task=task_loaded, n_classes=n_classes)

        col_types = {str(idx): str(row["type"]) for idx, row in prof.columns.iterrows()}
        free_text_share = float(mix.get("free_text", 0.0))
        short_cat_share = float(mix.get("categorical", 0.0) + mix.get("structured_code", 0.0) + mix.get("name", 0.0))

        profiled.append(
            {
                "table": tbl,
                "task": task_loaded,
                "n_classes": n_classes,
                "n_rows": n_rows,
                "n_train_f0": n_train_f0,
                "n_test_f0": n_test_f0,
                "n_cols_total": int(df.shape[1]),
                "n_struct": n_struct,
                "n_string": n_string,
                "parquet_kb": round(pq_kb, 1),
                "free_text_share": round(free_text_share, 4),
                "short_cat_code_share": round(short_cat_share, 4),
                "strable_mix": mix,
                "string_col_types": col_types,
                "stage1_text_regime": s1,
                "adaptive_budget": budget,
            }
        )

    # Select 6 Free-Text-dominated tables (highest free_text_share & median_words, balanced across tasks)
    free_cands = [p for p in profiled if p["free_text_share"] > 0.0]
    free_cands.sort(key=lambda x: (-x["free_text_share"], -x["stage1_text_regime"].get("median_words", 0.0), x["n_rows"]))

    selected_free: list[dict[str, Any]] = []
    # Guarantee task diversity (binary, multiclass, regression) if available
    for wanted_task in ("binary", "multiclass", "regression"):
        for c in free_cands:
            if c["task"] == wanted_task and c not in selected_free:
                selected_free.append(c)
                break
    for c in free_cands:
        if len(selected_free) >= 6:
            break
        if c not in selected_free:
            selected_free.append(c)

    # Select 6 Short-String / Categorical / Code-dominated tables (free_text_share == 0.0, balanced across tasks)
    used_names = {c["table"] for c in selected_free}
    short_cands = [
        p
        for p in profiled
        if p["table"] not in used_names and p["free_text_share"] == 0.0 and p["short_cat_code_share"] >= 0.75 and p["n_string"] >= 2
    ]
    short_cands.sort(key=lambda x: (-x["short_cat_code_share"], -x["n_string"], x["n_rows"]))

    selected_short: list[dict[str, Any]] = []
    for wanted_task in ("binary", "multiclass", "regression", "binary", "multiclass", "regression"):
        for c in short_cands:
            if c["task"] == wanted_task and c not in selected_short:
                selected_short.append(c)
                break
    for c in short_cands:
        if len(selected_short) >= 6:
            break
        if c not in selected_short:
            selected_short.append(c)

    for r in selected_short:
        r["group"] = "short_string_cat_code"
    for r in selected_free:
        r["group"] = "free_text_dominated"

    selected_12 = selected_short + selected_free
    return {
        "strable_version": strable.__version__ if hasattr(strable, "__version__") else "0.6.9",
        "hf_dataset": strable.datasets.HF_DATASET,
        "hf_revision": strable.datasets.HF_REVISION,
        "n_folds": int(strable.datasets.N_FOLDS),
        "n_tables_profiled": len(profiled),
        "n_selected": len(selected_12),
        "group_counts": {
            "short_string_cat_code": len(selected_short),
            "free_text_dominated": len(selected_free),
        },
        "task_counts": {t: sum(1 for r in selected_12 if r["task"] == t) for t in ("binary", "multiclass", "regression")},
        "tables": selected_12,
    }


def _quote_cost_cached(
    cache: dict[tuple[int, int, int, int], int],
    n_train: int,
    n_test: int,
    n_num_cols: int,
    n_str_cols: int = 0,
) -> int:
    """Call zero-cost tabpfn_client.estimate_cost(model_version='v4', n_estimators=4) with exact shape caching."""
    p_num = max(int(n_num_cols), 0)
    p_str = max(int(n_str_cols), 0)
    if p_num + p_str == 0:
        p_num = 1
    key = (int(n_train), int(n_test), p_num, p_str)
    if key in cache:
        return cache[key]

    if p_str == 0:
        X_tr = np.zeros((n_train, p_num), dtype=np.float32)
        X_te = np.zeros((n_test, p_num), dtype=np.float32)
    else:
        data_tr = {f"n{i}": np.zeros(n_train, dtype=np.float32) for i in range(p_num)}
        data_te = {f"n{i}": np.zeros(n_test, dtype=np.float32) for i in range(p_num)}
        for j in range(p_str):
            data_tr[f"s{j}"] = ["sample text entry for native tabpfn four quote"] * n_train
            data_te[f"s{j}"] = ["sample text entry for native tabpfn four quote"] * n_test
        X_tr = pd.DataFrame(data_tr)
        X_te = pd.DataFrame(data_te)

    resp = tabpfn_client.estimate_cost(X_tr, X_te, model_version="v4", n_estimators=4)
    cost = int(resp.estimated_cost)
    cache[key] = cost
    return cost


def run_zero_cost_token_preflight(
    mb_manifest: dict[str, Any],
    st_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Run exact zero-cost estimate_cost() preflight across MulTaBench Core-40 & STRABLE-12."""
    load_dotenv(ROOT / ".env")
    tok = os.environ.get("TABPFN_TOKEN", "")
    if not tok:
        raise RuntimeError("TABPFN_TOKEN not found in .env")
    tabpfn_client.set_access_token(tok)

    usage_before_str = str(tabpfn_client.get_api_usage())
    usage_before = _parse_usage_int(usage_before_str)

    q_cache: dict[tuple[int, int, int, int], int] = {}

    # 1. MulTaBench Core-40 per-dataset quotes
    mb_rows: list[dict[str, Any]] = []
    for d in mb_manifest["datasets"]:
        n_tr = int(d["n_train_10k"])
        n_te = int(d["n_test_10k"])
        p_st = int(d["n_struct"])
        n_txt = int(d["n_text"])
        mod = d["modality"]
        k_tot = int(d["adaptive_budget"]["k_total"])
        n_mm_mods = 2 if mod == "image-text" else 1

        c_l0 = _quote_cost_cached(q_cache, n_tr, n_te, max(p_st, 1), 0)
        c_l3a = _quote_cost_cached(q_cache, n_tr, n_te, p_st + 30 * n_mm_mods, 0)
        c_l5 = _quote_cost_cached(q_cache, n_tr, n_te, p_st + k_tot, 0)

        row = {
            "id": d["id"],
            "modality": mod,
            "task": d["task"],
            "n_train": n_tr,
            "n_test": n_te,
            "n_struct": p_st,
            "n_text": n_txt,
            "k_total": k_tot,
            "cost_L0_1f": c_l0,
            "cost_L3a_30pca_1f": c_l3a,
            "cost_L5_orthomm_1f": c_l5,
            "cost_L1_native_1f": None,
            "cost_L5_plus_native_1f": None,
        }
        if mod == "text":
            row["cost_L1_native_1f"] = _quote_cost_cached(q_cache, n_tr, n_te, p_st, max(n_txt, 1))
            row["cost_L5_plus_native_1f"] = _quote_cost_cached(q_cache, n_tr, n_te, p_st + k_tot, max(n_txt, 1))
        mb_rows.append(row)

    # 2. STRABLE-12 per-table quotes
    st_rows: list[dict[str, Any]] = []
    for t in st_manifest["tables"]:
        n_tr = int(t["n_train_f0"])
        n_te = int(t["n_test_f0"])
        p_st = int(t["n_struct"])
        p_str = int(t["n_string"])
        k_tot = int(t["adaptive_budget"]["k_total"])

        c_l0 = _quote_cost_cached(q_cache, n_tr, n_te, max(p_st, 1), 0)
        c_l1 = _quote_cost_cached(q_cache, n_tr, n_te, p_st, max(p_str, 1))
        c_l2 = _quote_cost_cached(q_cache, n_tr, n_te, p_st + k_tot, 0)
        c_l5 = _quote_cost_cached(q_cache, n_tr, n_te, p_st + k_tot, 0)
        c_l5_nat = _quote_cost_cached(q_cache, n_tr, n_te, p_st + k_tot, max(p_str, 1))

        st_rows.append(
            {
                "table": t["table"],
                "group": t["group"],
                "task": t["task"],
                "n_train": n_tr,
                "n_test": n_te,
                "n_struct": p_st,
                "n_string": p_str,
                "k_total": k_tot,
                "cost_L0_1f": c_l0,
                "cost_L1_native_1f": c_l1,
                "cost_L2_tfidf_1f": c_l2,
                "cost_L5_orthomm_1f": c_l5,
                "cost_L5_plus_native_1f": c_l5_nat,
            }
        )

    usage_after_str = str(tabpfn_client.get_api_usage())
    usage_after = _parse_usage_int(usage_after_str)
    delta_tokens = usage_after - usage_before
    if delta_tokens != 0:
        raise RuntimeError(f"Expected 0 paid token delta during preflight, got {delta_tokens}!")

    mb_l0_1f = sum(r["cost_L0_1f"] for r in mb_rows)
    mb_l3a_1f = sum(r["cost_L3a_30pca_1f"] for r in mb_rows)
    mb_l5_1f = sum(r["cost_L5_orthomm_1f"] for r in mb_rows)
    mb_l1_txt20_1f = sum(r["cost_L1_native_1f"] for r in mb_rows if r["cost_L1_native_1f"] is not None)
    mb_l5nat_txt20_1f = sum(r["cost_L5_plus_native_1f"] for r in mb_rows if r["cost_L5_plus_native_1f"] is not None)

    st_l0_1f = sum(r["cost_L0_1f"] for r in st_rows)
    st_l1_1f = sum(r["cost_L1_native_1f"] for r in st_rows)
    st_l2_1f = sum(r["cost_L2_tfidf_1f"] for r in st_rows)
    st_l5_1f = sum(r["cost_L5_orthomm_1f"] for r in st_rows)
    st_l5nat_1f = sum(r["cost_L5_plus_native_1f"] for r in st_rows)

    summary = {
        "model_version": "v4",
        "n_estimators": 4,
        "pricing_version": "tabpfn_v4_2026_11",
        "unique_estimate_cost_calls": len(q_cache),
        "usage_before_str": usage_before_str,
        "usage_after_str": usage_after_str,
        "usage_before": usage_before,
        "usage_after": usage_after,
        "token_delta_verified": delta_tokens,
        "totals": {
            "multabench_core40_1fold_L0_drop_mm": mb_l0_1f,
            "multabench_core40_1fold_L3a_naive_30pca": mb_l3a_1f,
            "multabench_core40_1fold_L5_adaptive_orthomm": mb_l5_1f,
            "multabench_text20_1fold_L1_native_text": mb_l1_txt20_1f,
            "multabench_text20_1fold_L5_plus_native": mb_l5nat_txt20_1f,
            "multabench_core40_3fold_L0_drop_mm": 3 * mb_l0_1f,
            "multabench_core40_3fold_L5_adaptive_orthomm": 3 * mb_l5_1f,
            "strable12_1fold_L0_drop_mm": st_l0_1f,
            "strable12_1fold_L1_native_text": st_l1_1f,
            "strable12_1fold_L2_tfidf": st_l2_1f,
            "strable12_1fold_L5_adaptive_orthomm": st_l5_1f,
            "strable12_1fold_L5_plus_native": st_l5nat_1f,
            "combined_1fold_all_scopes": (
                mb_l0_1f + mb_l3a_1f + mb_l5_1f + mb_l1_txt20_1f + mb_l5nat_txt20_1f
                + st_l0_1f + st_l1_1f + st_l2_1f + st_l5_1f + st_l5nat_1f
            ),
        },
        "multabench_core40_per_dataset": mb_rows,
        "strable12_per_table": st_rows,
    }
    return summary


def main() -> None:
    t0 = time.perf_counter()
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    print("1/3 Auditing MulTaBench Core-40 metadata...")
    mb_manifest = build_multabench_core40_manifest()
    (MANIFEST_DIR / "multabench_core40_manifest.json").write_text(json.dumps(mb_manifest, indent=2))
    print(f"  Saved multabench_core40_manifest.json ({mb_manifest['n_datasets']} datasets, max_classes={mb_manifest['max_n_classes']})")

    print("2/3 Auditing STRABLE-12 compact tables via strable.profile()...")
    st_manifest = build_strable_12_manifest()
    (MANIFEST_DIR / "strable_12_manifest.json").write_text(json.dumps(st_manifest, indent=2))
    print(f"  Saved strable_12_manifest.json ({st_manifest['n_selected']} tables: {st_manifest['group_counts']}, tasks={st_manifest['task_counts']})")

    print("3/3 Running zero-cost TabPFN-4 estimate_cost() preflight...")
    preflight = run_zero_cost_token_preflight(mb_manifest, st_manifest)
    preflight["runtime_sec"] = round(time.perf_counter() - t0, 2)
    (EVAL_DIR / "phase0_token_preflight.json").write_text(json.dumps(preflight, indent=2))
    print(f"  Saved phase0_token_preflight.json (delta={preflight['token_delta_verified']} tokens, calls={preflight['unique_estimate_cost_calls']})")
    print("=== PREFLIGHT TOTALS ===")
    print(json.dumps(preflight["totals"], indent=2))


if __name__ == "__main__":
    main()
