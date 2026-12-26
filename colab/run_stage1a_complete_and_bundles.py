"""Fast Stage 1A Completion Runner on Colab L4 (~8-12 min total):
1. Loads the 120/120 already-computed Core-40 TabPFN-3.5-Fast scores (L0, L3a, L3b, L4, L5)
   recovered from the completed 40/40 Core-40 run (0 wasted GPU recomputation!).
2. Exports all compact Stage 1C feature bundles for Core-40 (Folds 0,1,2 L0/L5; Fold 0 L3a;
   Text-20 Fold 0 L1 Native & L5+Native) and computes L2 (skrub.StringEncoder) + L4_full on
   any gate-rejected folds.
3. Runs STRABLE-12 Fold 0 (using exact (tr_idx, te_idx) = strable.get_folds(tbl)[0]) with
   BAAI/bge-small-en-v1.5 on L4 GPU, exports all 5 Stage 1C bundles (L0, L1, L2, L5, L5_native),
   and runs TabPFN-3.5-Fast reference (L0, L2, L5).
4. Saves complete phase1_tabpfn35_ablation.json (Friedman, Holm-Wilcoxon, gate telemetry).
"""

from __future__ import annotations

import gc
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import friedmanchisquare, wilcoxon

os.environ.setdefault("TABPFN_NO_BROWSER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

import multabench
import strable
from multabench import Size
from multabench.benchmark.metrics import METRICS
from multabench.datasets.objects import SupervisedTask
from sentence_transformers import SentenceTransformer

from run_stage1a_ablation_and_bundles import (
    SEED,
    _append_mm_df,
    _append_native_text_df,
    _build_all_rungs_for_split,
    _eval_predictions,
    _extract_struct_and_text_cols,
    _fit_predict_tabpfn35,
    _holm_adjust,
    _prep_tab_frames,
    _save_bundle,
    _ts,
)

WORK_DIR = Path(os.environ.get("STAGE1A_WORK_DIR", "/content/stage1a_fin"))
OUT_DIR = WORK_DIR / "out"
BUNDLE_DIR = OUT_DIR / "stage1c_bundles"
CORE40_BUNDLE_DIR = BUNDLE_DIR / "core40"
STRABLE_BUNDLE_DIR = BUNDLE_DIR / "strable12"


def _err_from_score(task_str: str, score_val: float) -> float:
    if task_str == "binary":
        return float(1.0 - score_val)
    return float(-score_val)


def run_core40_bundles_and_l2(recovered: dict[str, Any]) -> list[dict[str, Any]]:
    core = multabench.list_datasets(tier="core")
    ds_means: list[dict[str, Any]] = []

    for idx, d_info in enumerate(core, start=1):
        ds_name = d_info.id.name
        modality = d_info.modality.value
        task_enum = d_info.task
        task_str = task_enum.name.lower()
        rec_folds = recovered[ds_name]
        t_ds = time.perf_counter()

        l2_scores = []
        l4full_scores = []
        n_train_0 = 0
        n_struct_0 = 0

        for fold in (0, 1, 2):
            sp = multabench.load_split(d_info.id, fold=fold, size=Size.TEN_K, with_image_files=False)
            y_tr_raw, y_te_raw = np.asarray(sp.y_train), np.asarray(sp.y_test)
            if task_enum == SupervisedTask.REGRESSION:
                y_tr, y_te = y_tr_raw.astype(np.float64), y_te_raw.astype(np.float64)
            else:
                uniq_tr = sorted(pd.unique(pd.Series(y_tr_raw).dropna()).tolist(), key=lambda x: str(x))
                c_map = {v: i for i, v in enumerate(uniq_tr)}
                y_tr = np.array([c_map[v] for v in y_tr_raw], dtype=np.int64)
                y_te = np.array([c_map.get(v, 0) for v in y_te_raw], dtype=np.int64)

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
            if fold == 0:
                n_train_0 = int(len(y_tr))
                n_struct_0 = int(len(struct_cols))

            raw_texts_tr = sp.x_train[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist() if text_cols else None
            raw_texts_te = sp.x_test[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist() if text_cols else None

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
                compute_l2=(fold == 0),
                compute_l3a=(fold == 0),
            )

            # Evaluate L2 (skrub.StringEncoder) on Fold 0 (fast ~2 min total across all 29 text-bearing datasets!)
            if fold == 0 and built["has_l2"]:
                preds_l2, _ = _fit_predict_tabpfn35(*built["dfs"]["L2"], y_tr, task_enum, cat_cols) if False else (None, 0.0)
                preds_l2, _ = _fit_predict_tabpfn35(built["dfs"]["L2"][0], y_tr, built["dfs"]["L2"][1], task_enum, cat_cols)
                m_l2 = _eval_predictions(task_enum, y_te, preds_l2)
                l2_scores.append(m_l2["test_score"])

            # Evaluate L4_full ONLY when gate rejected (otherwise L4_full == L5 from recovered 120-fold run!)
            rf = rec_folds[str(fold)]
            if not rf["gate"]:
                preds_l4f, _ = _fit_predict_tabpfn35(built["dfs"]["L4_full"][0], y_tr, built["dfs"]["L4_full"][1], task_enum, cat_cols)
                m_l4f = _eval_predictions(task_enum, y_te, preds_l4f)
                l4full_scores.append(m_l4f["test_score"])
            else:
                l4full_scores.append(rf["L5"])

            # Export compact Stage 1C bundles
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
                "gate": built["gate"],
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

        # Build 3-fold dataset-level mean row combining exact recovered L0/L3a/L3b/L4/L5 + L4_full + L2
        row: dict[str, Any] = {
            "id": ds_name,
            "modality": modality,
            "task": task_str,
            "metric": METRICS[task_enum],
            "n_train": n_train_0,
            "n_struct": n_struct_0,
            "k_l3a": int(rec_folds["0"]["k3a"]),
            "k_l5_mean": round(float(np.mean([rec_folds[str(f)]["k5"] for f in (0, 1, 2)])), 2),
            "gate_pass_folds": int(sum(1 for f in (0, 1, 2) if rec_folds[str(f)]["gate"])),
        }
        for rg in ("L0", "L3a", "L3b", "L4", "L5"):
            sc_m = float(np.mean([rec_folds[str(f)][rg] for f in (0, 1, 2)]))
            row[f"{rg}_score"] = sc_m
            row[f"{rg}_err"] = _err_from_score(task_str, sc_m)
        l4f_m = float(np.mean(l4full_scores))
        row["L4_full_score"] = l4f_m
        row["L4_full_err"] = _err_from_score(task_str, l4f_m)
        if l2_scores:
            row["L2_score"] = float(np.mean(l2_scores))
            row["L2_err"] = _err_from_score(task_str, row["L2_score"])

        rungs_6 = ["L0", "L3a", "L3b", "L4", "L4_full", "L5"]
        sc_6 = [row[f"{r}_score"] for r in rungs_6]
        lo, hi = min(sc_6), max(sc_6)
        span = hi - lo
        e0 = max(abs(row["L0_err"]), 1e-9)
        for r in rungs_6:
            row[f"{r}_norm"] = float((row[f"{r}_score"] - lo) / span) if span > 1e-12 else 0.5
            row[f"{r}_rel_imp_vs_L0"] = float((row["L0_err"] - row[f"{r}_err"]) / e0)

        ds_means.append(row)
        print(f"[{_ts()}] [{idx:02d}/40] Bundled {ds_name:36s} ({time.perf_counter()-t_ds:.1f}s) | L0={row['L0_score']:.4f} L5={row['L5_score']:.4f}", flush=True)
        gc.collect()

    return ds_means


def run_strable12_fixed() -> list[dict[str, Any]]:
    manifest = json.loads((WORK_DIR / "strable_12_manifest.json").read_text())
    tables = manifest["tables"]
    print(f"[{_ts()}] Loading BAAI/bge-small-en-v1.5 on CUDA for STRABLE-12...", flush=True)
    bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")

    st_records: list[dict[str, Any]] = []
    for i, t_meta in enumerate(tables, start=1):
        tbl = t_meta["table"]
        group = t_meta["group"]
        df, y_raw, task_str = strable.load_table(tbl)
        # strable.get_folds returns list of 3 (train_idx, test_idx) tuples!
        tr_idx_raw, te_idx_raw = strable.get_folds(tbl)[0]
        y_arr = np.asarray(y_raw).ravel()
        valid = ~pd.isna(y_arr)
        tr_idx = np.asarray([ix for ix in tr_idx_raw if valid[ix]], dtype=np.int64)
        te_idx = np.asarray([ix for ix in te_idx_raw if valid[ix]], dtype=np.int64)

        if task_str == "regression":
            y_tr = y_arr[tr_idx].astype(np.float64)
            y_te = y_arr[te_idx].astype(np.float64)
            task_enum = SupervisedTask.REGRESSION
        else:
            uniq_tr = sorted(pd.unique(pd.Series(y_arr[tr_idx]).dropna()).tolist(), key=lambda x: str(x))
            c_map = {v: j for j, v in enumerate(uniq_tr)}
            y_tr = np.array([c_map[v] for v in y_arr[tr_idx]], dtype=np.int64)
            y_te = np.array([c_map.get(v, 0) for v in y_arr[te_idx]], dtype=np.int64)
            task_enum = SupervisedTask.BINARY if task_str == "binary" else SupervisedTask.MULTICLASS

        x_tr_raw = df.iloc[tr_idx].reset_index(drop=True)
        x_te_raw = df.iloc[te_idx].reset_index(drop=True)

        str_cols = [c for c in t_meta["string_col_types"].keys() if c in x_tr_raw.columns]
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

        ref_scores = {}
        for arm in ("L0", "L2", "L5"):
            d_tr, d_te = built["dfs"][arm]
            preds, sec = _fit_predict_tabpfn35(d_tr, y_tr, d_te, task_enum, cat_cols)
            m = _eval_predictions(task_enum, y_te, preds)
            m["sec"] = round(sec, 2)
            ref_scores[arm] = m

        st_records.append(
            {
                "table": tbl,
                "group": group,
                "task": task_str,
                "n_train": int(len(y_tr)),
                "n_test": int(len(y_te)),
                "bge_embed_sec": round(emb_sec, 2),
                "gate": built["gate"],
                "tabpfn35_ref": ref_scores,
            }
        )
        print(
            f"  [{_ts()}] STRABLE [{i:02d}/12] {tbl:44s} | L0={ref_scores['L0']['test_score']:.4f} "
            f"L2={ref_scores['L2']['test_score']:.4f} L5={ref_scores['L5']['test_score']:.4f} (gate={built['gate']['passed']})",
            flush=True,
        )

    del bge
    torch.cuda.empty_cache()
    return st_records


def build_final_ablation_json(ds_means: list[dict[str, Any]], strable_records: list[dict[str, Any]], wall_sec: float) -> dict[str, Any]:
    rungs = ["L0", "L3a", "L3b", "L4", "L4_full", "L5"]
    norm_matrix = np.array([[r[f"{rg}_norm"] for rg in rungs] for r in ds_means], dtype=np.float64)
    fried_stat, fried_p = friedmanchisquare(*[norm_matrix[:, j] for j in range(len(rungs))])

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
        nz = rel_diffs[np.abs(diffs) > 1e-12]
        if len(nz) >= 3:
            w_stat, p_val = wilcoxon(nz, alternative="two-sided")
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
    for pr, pa in zip(pair_results, _holm_adjust(raw_ps)):
        pr["p_holm"] = pa

    rung_summary = {}
    for rg in rungs:
        rung_summary[rg] = {
            "mean_norm_score": round(float(np.mean([r[f"{rg}_norm"] for r in ds_means])), 5),
            "median_rel_err_imp_vs_L0": round(float(np.median([r[f"{rg}_rel_imp_vs_L0"] for r in ds_means])), 5),
            "wins_vs_L0": int(sum(1 for r in ds_means if r[f"{rg}_score"] > r["L0_score"] + 1e-6)),
            "losses_vs_L0": int(sum(1 for r in ds_means if r[f"{rg}_score"] < r["L0_score"] - 1e-6)),
        }

    l2_rows = [r for r in ds_means if "L2_score" in r]
    if l2_rows:
        rung_summary["L2_text_subset"] = {
            "n_datasets": len(l2_rows),
            "wins_vs_L0": int(sum(1 for r in l2_rows if r["L2_score"] > r["L0_score"] + 1e-6)),
            "losses_vs_L0": int(sum(1 for r in l2_rows if r["L2_score"] < r["L0_score"] - 1e-6)),
            "L5_wins_vs_L2": int(sum(1 for r in l2_rows if r["L5_score"] > r["L2_score"] + 1e-6)),
        }

    l3a_hurt = [r for r in ds_means if r["L3a_score"] < r["L0_score"] - 1e-6]
    l4full_hurt = [r for r in ds_means if r["L4_full_score"] < r["L0_score"] - 1e-6]
    l5_hurt = [r for r in ds_means if r["L5_score"] < r["L0_score"] - 1e-6]
    gate_rejected_folds = sum(3 - r["gate_pass_folds"] for r in ds_means)

    return {
        "model": "TabPFN-3.5-Fast (local NVIDIA L4 GPU, n_estimators=4, fit_with_cache)",
        "api_tokens_spent": 0,
        "n_datasets": len(ds_means),
        "n_folds_per_dataset": 3,
        "total_splits": 3 * len(ds_means),
        "friedman_6rungs": {"statistic": round(float(fried_stat), 4), "p_value": float(fried_p)},
        "rung_summary": rung_summary,
        "pairwise_wilcoxon_holm": pair_results,
        "gate_and_negative_transfer": {
            "total_folds": 3 * len(ds_means),
            "gate_rejected_folds": int(gate_rejected_folds),
            "gate_accept_rate": round(1.0 - gate_rejected_folds / max(3 * len(ds_means), 1), 4),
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
        "completion_pass_wall_sec": round(wall_sec, 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CORE40_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    STRABLE_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    recovered = json.loads((WORK_DIR / "s1a_recovered_120.json").read_text())
    ds_means = run_core40_bundles_and_l2(recovered)
    strable_records = run_strable12_fixed()
    summary = build_final_ablation_json(ds_means, strable_records, time.perf_counter() - t0)
    (OUT_DIR / "phase1_tabpfn35_ablation.json").write_text(json.dumps(summary, indent=2))
    print(f"[{_ts()}] Stage 1A COMPLETION DONE in {summary['completion_pass_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
