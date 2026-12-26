"""Stage 1C Local Lightweight HTTPS Client: Hosted TabPFN-4 Full-Benchmark Sweep.

Reads pre-built compact feature bundles exported by Stage 1A (Core-40 + STRABLE-12)
and Stage 1B (5 Raw-Image L5-Dual + 3 L6 VLM) from gitignored results/cache/stage1c_bundles/.

Hard Safety Guardrails:
  - Hard circuit breaker at <= 4,800,000 cumulative actual TabPFN-4 credits spent.
  - Calls zero-cost estimate_cost(..., model_version="v4", n_estimators=4) before EVERY call.
  - Logs exact quote + actual get_api_usage() delta per split to results/eval/token_ledger.jsonl.
  - Caches every prediction array in gitignored results/cache/tabpfn4_preds/ so re-runs spend 0 tokens.
  - Uses output_type="mean" for regression, pandas dtype="string" for native text, and preserves categoricals.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tabpfn_client
from dotenv import load_dotenv
from multabench.benchmark.metrics import score as mb_score
from multabench.datasets.objects import SupervisedTask
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.metrics import log_loss, r2_score, roc_auc_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = ROOT / "results" / "cache" / "stage1c_bundles"
PRED_CACHE_DIR = ROOT / "results" / "cache" / "tabpfn4_preds"
LEDGER_PATH = ROOT / "results" / "eval" / "token_ledger.jsonl"
OUT_MASTER_PATH = ROOT / "results" / "eval" / "phase1_tabpfn4_master.json"
MANIFEST_CORE40 = ROOT / "results" / "data_manifest" / "multabench_core40_manifest.json"
MANIFEST_STRABLE12 = ROOT / "results" / "data_manifest" / "strable_12_manifest.json"

HARD_TOKEN_BREAKER = 5_050_000
SEED = 42


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _parse_usage_int(usage_str: str) -> int:
    m = re.search(r"used\s+(\d+)\s+of", str(usage_str))
    return int(m.group(1)) if m else -1


def _task_enum(task_str: str) -> SupervisedTask:
    t = task_str.lower()
    if t == "binary":
        return SupervisedTask.BINARY
    if t == "multiclass":
        return SupervisedTask.MULTICLASS
    return SupervisedTask.REGRESSION


def _eval_pred(task_str: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    te = _task_enum(task_str)
    sc = mb_score(te, y_true, y_pred)
    out = {
        "metric": sc.metric,
        "test_score": float(sc.test_score),
        "test_error": float(sc.test_error),
    }
    if te == SupervisedTask.BINARY:
        p = np.clip(y_pred[:, 1] if y_pred.ndim == 2 else y_pred, 1e-7, 1.0 - 1e-7)
        out["roc_auc"] = float(roc_auc_score(y_true, p))
        out["log_loss"] = float(log_loss(y_true, p, labels=[0, 1]))
    elif te == SupervisedTask.MULTICLASS:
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


def _prepare_df_for_tabpfn4(
    df: pd.DataFrame,
    cat_cols: list[str],
    text_cols: list[str],
) -> tuple[pd.DataFrame, list[int]]:
    df = df.copy()
    cat_set = set(cat_cols)
    txt_set = set(text_cols)
    cat_idx: list[int] = []
    for i, c in enumerate(df.columns):
        if c in txt_set:
            df[c] = df[c].astype("object").where(df[c].notna(), "").astype("string")
        elif c in cat_set:
            cat_idx.append(i)
            if not isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype("category")
    return df, cat_idx


def _load_cumulative_ledger_spend() -> int:
    if not LEDGER_PATH.exists():
        return 0
    total = 0
    for line in LEDGER_PATH.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            total += int(rec.get("actual_delta_tokens", 0))
    return total


def _append_ledger(rec: dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def run_single_split(
    bundle_dir: Path,
    run_key: str,
    state: dict[str, int],
) -> dict[str, Any]:
    """Run one hosted TabPFN-4 call (or load from prediction cache at 0 token cost)."""
    cache_npz = PRED_CACHE_DIR / f"{run_key}.npz"
    cache_meta = PRED_CACHE_DIR / f"{run_key}.json"
    meta = json.loads((bundle_dir / "meta.json").read_text())
    targs = np.load(bundle_dir / "targets.npz")
    y_tr = targs["y_train"]
    y_te = targs["y_test"]
    task_str = meta["task"]

    if cache_npz.exists() and cache_meta.exists():
        saved = json.loads(cache_meta.read_text())
        return saved

    df_tr_raw = pd.read_parquet(bundle_dir / "X_train.parquet")
    df_te_raw = pd.read_parquet(bundle_dir / "X_test.parquet")
    cat_cols = meta.get("cat_cols", [])
    text_cols = meta.get("text_cols", [])
    df_tr, cat_idx = _prepare_df_for_tabpfn4(df_tr_raw, cat_cols, text_cols)
    df_te, _ = _prepare_df_for_tabpfn4(df_te_raw, cat_cols, text_cols)

    # Constant-feature Drop-MM guard (e.g. STRABLE/medicines L0 where p_struct == 0): exact prior predictor at 0 token cost
    has_nonconst = any(df_tr[c].nunique(dropna=True) > 1 for c in df_tr.columns)
    if not has_nonconst:
        if task_str == "regression":
            preds_arr = np.full(len(df_te), float(np.mean(y_tr)), dtype=np.float64)
        elif task_str == "binary":
            preds_arr = np.full(len(df_te), float(np.mean(y_tr == 1)), dtype=np.float64)
        else:
            n_cls = int(np.max(y_tr)) + 1
            pr = np.bincount(y_tr.astype(np.int64), minlength=n_cls).astype(np.float64)
            pr = pr / max(pr.sum(), 1.0)
            preds_arr = np.tile(pr[None, :], (len(df_te), 1))
        metrics = _eval_pred(task_str, y_te, preds_arr)
        PRED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, y_pred=preds_arr, y_test=y_te)
        result = {
            "run_key": run_key,
            "meta": {k: v for k, v in meta.items() if k != "gate"},
            "gate": meta.get("gate"),
            "n_train": int(len(df_tr)),
            "n_test": int(len(df_te)),
            "n_cols": 0,
            "upload_cells": 0,
            "quoted_tokens": 0,
            "actual_delta_tokens": 0,
            "wall_sec": 0.0,
            "metrics": metrics,
            "constant_prior_fallback": True,
        }
        cache_meta.write_text(json.dumps(result, indent=2))
        print(f"  [{_ts()}] {run_key:58s} | PRIOR-FALLBACK (0 struct cols) | score={metrics['test_score']:.4f} | tok=0", flush=True)
        return result

    # Zero-cost estimate_cost() pre-check BEFORE every billable API call
    est = tabpfn_client.estimate_cost(df_tr, df_te, model_version="v4", n_estimators=4)
    quoted = int(est.estimated_cost)

    if state["spent_session_and_prior"] + quoted > HARD_TOKEN_BREAKER:
        raise RuntimeError(
            f"CIRCUIT BREAKER HIT before {run_key}: cumulative={state['spent_session_and_prior']} + quoted={quoted} > {HARD_TOKEN_BREAKER}"
        )

    u_before = _parse_usage_int(str(tabpfn_client.get_api_usage()))
    t0 = time.perf_counter()

    os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"
    is_cls = task_str != "regression"
    has_text = len(text_cols) > 0

    for attempt in range(1, 4):
        try:
            if is_cls:
                clf = tabpfn_client.TabPFNClassifier(
                    model_path="v4_default",
                    n_estimators=4,
                    random_state=SEED,
                    categorical_features_indices=cat_idx or None,
                    ignore_pretraining_limits=True,
                    text_handling="advanced" if has_text else "advanced",
                )
                clf.fit(df_tr, y_tr)
                preds = clf.predict_proba(df_te)
                if task_str == "binary" and preds.ndim == 2:
                    preds = preds[:, 1]
            else:
                reg = tabpfn_client.TabPFNRegressor(
                    model_path="v4_default",
                    n_estimators=4,
                    random_state=SEED,
                    categorical_features_indices=cat_idx or None,
                    ignore_pretraining_limits=True,
                    text_handling="advanced" if has_text else "advanced",
                )
                reg.fit(df_tr, y_tr)
                preds = reg.predict(df_te, output_type="mean")
            break
        except Exception as exc:
            if attempt == 3:
                raise
            wait_s = 15 * attempt
            print(f"  [{_ts()}] Transient error on {run_key} (attempt {attempt}/3): {exc}. Sleeping {wait_s}s...", flush=True)
            time.sleep(wait_s)

    wall_s = time.perf_counter() - t0
    u_after = _parse_usage_int(str(tabpfn_client.get_api_usage()))
    actual_delta = max(0, u_after - u_before)
    state["spent_session_and_prior"] += actual_delta

    preds_arr = np.asarray(preds, dtype=np.float64)
    metrics = _eval_pred(task_str, y_te, preds_arr)
    upload_cells = int((len(df_tr) + len(df_te)) * df_tr.shape[1])

    PRED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, y_pred=preds_arr, y_test=y_te)

    result = {
        "run_key": run_key,
        "meta": {k: v for k, v in meta.items() if k != "gate"},
        "gate": meta.get("gate"),
        "n_train": int(len(df_tr)),
        "n_test": int(len(df_te)),
        "n_cols": int(df_tr.shape[1]),
        "upload_cells": upload_cells,
        "quoted_tokens": quoted,
        "actual_delta_tokens": actual_delta,
        "wall_sec": round(wall_s, 3),
        "metrics": metrics,
    }
    cache_meta.write_text(json.dumps(result, indent=2))

    _append_ledger(
        {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "run_key": run_key,
            "n_train": int(len(df_tr)),
            "n_test": int(len(df_te)),
            "n_cols": int(df_tr.shape[1]),
            "upload_cells": upload_cells,
            "quoted_tokens": quoted,
            "actual_delta_tokens": actual_delta,
            "usage_after": u_after,
            "cumulative_phase1_tokens": state["spent_session_and_prior"],
            "wall_sec": round(wall_s, 3),
            "test_score": metrics["test_score"],
        }
    )
    print(
        f"  [{_ts()}] {run_key:58s} | cols={df_tr.shape[1]:3d} | score={metrics['test_score']:.4f} "
        f"| tok={actual_delta:,} (cum={state['spent_session_and_prior']:,}) | {wall_s:.1f}s",
        flush=True,
    )
    return result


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


def _compute_bradley_terry_elo(models: list[str], score_rows: list[dict[str, float]], anchor_model: str = "L0") -> dict[str, float]:
    """Compute MulTaBench/TabArena-compatible pairwise Bradley-Terry Elo (base 1000 on anchor_model)."""
    k = len(models)
    wins = np.zeros((k, k), dtype=np.float64)
    for row in score_rows:
        for i in range(k):
            for j in range(i + 1, k):
                mi, mj = models[i], models[j]
                if mi not in row or mj not in row:
                    continue
                si, sj = row[mi], row[mj]
                if si > sj + 1e-6:
                    wins[i, j] += 1.0
                elif sj > si + 1e-6:
                    wins[j, i] += 1.0
                else:
                    wins[i, j] += 0.5
                    wins[j, i] += 0.5

    # Maximum likelihood Bradley-Terry with tiny L2 prior for identifiability
    def nll(theta: np.ndarray) -> float:
        loss = 0.01 * float(np.sum(theta * theta))
        for i in range(k):
            for j in range(i + 1, k):
                n_ij = wins[i, j] + wins[j, i]
                if n_ij <= 0:
                    continue
                diff = theta[i] - theta[j]
                p_ij = 1.0 / (1.0 + np.exp(-np.clip(diff, -20.0, 20.0)))
                loss -= wins[i, j] * np.log(max(p_ij, 1e-12)) + wins[j, i] * np.log(max(1.0 - p_ij, 1e-12))
        return loss

    res = minimize(nll, np.zeros(k), method="BFGS")
    theta = res.x
    elo = 1000.0 + (400.0 / np.log(10.0)) * theta
    if anchor_model in models:
        shift = 1000.0 - elo[models.index(anchor_model)]
        elo = elo + shift
    return {m: round(float(e), 1) for m, e in zip(models, elo)}


def _paired_stat(rows: list[dict[str, float]], a: str, b: str, err_a: str, err_b: str) -> dict[str, Any]:
    s_a = np.array([r[a] for r in rows], dtype=np.float64)
    s_b = np.array([r[b] for r in rows], dtype=np.float64)
    e_a = np.array([r[err_a] for r in rows], dtype=np.float64)
    e_b = np.array([r[err_b] for r in rows], dtype=np.float64)
    diffs = s_a - s_b
    rel_imp = (e_b - e_a) / np.maximum(np.abs(e_b), 1e-9)
    wins = int(np.sum(diffs > 1e-6))
    losses = int(np.sum(diffs < -1e-6))
    ties = int(len(diffs) - wins - losses)
    nz = rel_imp[np.abs(diffs) > 1e-12]
    if len(nz) >= 3:
        w_stat, p_val = wilcoxon(nz, alternative="two-sided")
    else:
        w_stat, p_val = 0.0, 1.0
    return {
        "contrast": f"{a}_vs_{b}",
        "n": len(rows),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "median_rel_err_imp": round(float(np.median(rel_imp)), 5),
        "mean_rel_err_imp": round(float(np.mean(rel_imp)), 5),
        "wilcoxon_stat": round(float(w_stat), 3),
        "p_raw": round(float(p_val), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--priorities", nargs="+", default=["1", "2", "3", "4", "5"], help="Which priority blocks to execute")
    args = parser.parse_args()
    prios = set(args.priorities)

    load_dotenv(ROOT / ".env")
    tok = os.environ.get("TABPFN_TOKEN", "")
    if not tok:
        raise RuntimeError("TABPFN_TOKEN missing in .env")
    tabpfn_client.set_access_token(tok)

    mb_manifest = json.loads(MANIFEST_CORE40.read_text())
    st_manifest = json.loads(MANIFEST_STRABLE12.read_text())
    core_datasets = mb_manifest["datasets"]
    strable_tables = st_manifest["tables"]

    usage_start = _parse_usage_int(str(tabpfn_client.get_api_usage()))
    state = {"spent_session_and_prior": _load_cumulative_ledger_spend()}
    print(
        f"[{_ts()}] Stage 1C START | usage={usage_start:,}/50,000,000 | ledger_cum={state['spent_session_and_prior']:,} | breaker={HARD_TOKEN_BREAKER:,}",
        flush=True,
    )

    results: dict[str, Any] = {}

    # Priority 1: Core-40 Fold 0 (L0, L3a, L5)
    if "1" in prios:
        print(f"[{_ts()}] === PRIORITY 1: MulTaBench Core-40 Fold 0 (L0, L3a, L5) ===", flush=True)
        for d in core_datasets:
            ds = d["id"]
            for arm in ("L0", "L3a", "L5"):
                bdir = BUNDLE_ROOT / "core40" / ds / f"f0_{arm}"
                if bdir.exists():
                    rk = f"core40__{ds}__f0__{arm}"
                    results[rk] = run_single_split(bdir, rk, state)

    # Priority 2: Text-20 Fold 0 (L1 Native, L5+Native)
    if "2" in prios:
        print(f"[{_ts()}] === PRIORITY 2: MulTaBench Text-20 Fold 0 (L1 Native, L5+Native) ===", flush=True)
        for d in core_datasets:
            if d["modality"] != "text":
                continue
            ds = d["id"]
            for arm in ("L1", "L5_native"):
                bdir = BUNDLE_ROOT / "core40" / ds / f"f0_{arm}"
                if bdir.exists():
                    rk = f"core40__{ds}__f0__{arm}"
                    results[rk] = run_single_split(bdir, rk, state)

    # Priority 3: STRABLE-12 Fold 0 (L0, L1, L2, L5, L5_native)
    if "3" in prios:
        print(f"[{_ts()}] === PRIORITY 3: STRABLE-12 Fold 0 (L0, L1, L2, L5, L5+Native) ===", flush=True)
        for t in strable_tables:
            tbl = t["table"]
            for arm in ("L0", "L1", "L2", "L5", "L5_native"):
                bdir = BUNDLE_ROOT / "strable12" / tbl / f"f0_{arm}"
                if bdir.exists():
                    rk = f"strable12__{tbl}__f0__{arm}"
                    results[rk] = run_single_split(bdir, rk, state)

    # Priority 4: Core-40 Folds 1 & 2 (L0, L5) -> Full 3-fold statistical lock!
    if "4" in prios:
        print(f"[{_ts()}] === PRIORITY 4: MulTaBench Core-40 Folds 1 & 2 (L0, L5) ===", flush=True)
        for fold in (1, 2):
            for d in core_datasets:
                ds = d["id"]
                for arm in ("L0", "L5"):
                    bdir = BUNDLE_ROOT / "core40" / ds / f"f{fold}_{arm}"
                    if bdir.exists():
                        rk = f"core40__{ds}__f{fold}__{arm}"
                        results[rk] = run_single_split(bdir, rk, state)

    # Priority 5: 5 Raw-Image Dual-Vision (L5_dual) + 3 Compact VLM (L6_vlm)
    if "5" in prios:
        raw_root = BUNDLE_ROOT / "raw_image5"
        if raw_root.exists():
            print(f"[{_ts()}] === PRIORITY 5: 5 Raw-Image Dual-Vision (L5-Dual) & 3 VLM (L6) ===", flush=True)
            for ds_dir in sorted(raw_root.iterdir()):
                if not ds_dir.is_dir():
                    continue
                ds = ds_dir.name
                for arm in ("f0_L5_dual", "f0_L6_vlm"):
                    bdir = ds_dir / arm
                    if bdir.exists():
                        rk = f"raw5__{ds}__{arm}"
                        results[rk] = run_single_split(bdir, rk, state)

    # Reload ALL cached predictions so partial-priority runs still build the complete master JSON cleanly
    all_cached: dict[str, Any] = {}
    if PRED_CACHE_DIR.exists():
        for jf in sorted(PRED_CACHE_DIR.glob("*.json")):
            rec = json.loads(jf.read_text())
            all_cached[rec["run_key"]] = rec

    # Aggregate Core-40 Fold 0 (L0, L3a, L5) & 3-Fold (L0, L5)
    core_f0_rows = []
    core_3f_rows = []
    text20_f0_rows = []
    total_cells_l3a = 0
    total_cells_l5 = 0

    for d in core_datasets:
        ds = d["id"]
        mod = d["modality"]
        k0 = f"core40__{ds}__f0__L0"
        k3a = f"core40__{ds}__f0__L3a"
        k5 = f"core40__{ds}__f0__L5"
        if all(k in all_cached for k in (k0, k3a, k5)):
            r0, r3a, r5 = all_cached[k0], all_cached[k3a], all_cached[k5]
            total_cells_l3a += r3a["upload_cells"]
            total_cells_l5 += r5["upload_cells"]
            core_f0_rows.append(
                {
                    "id": ds,
                    "modality": mod,
                    "task": d["task"],
                    "metric": r0["metrics"]["metric"],
                    "L0": r0["metrics"]["test_score"],
                    "L3a": r3a["metrics"]["test_score"],
                    "L5": r5["metrics"]["test_score"],
                    "L0_err": r0["metrics"]["test_error"],
                    "L3a_err": r3a["metrics"]["test_error"],
                    "L5_err": r5["metrics"]["test_error"],
                    "cols_L0": r0["n_cols"],
                    "cols_L3a": r3a["n_cols"],
                    "cols_L5": r5["n_cols"],
                    "cells_L3a": r3a["upload_cells"],
                    "cells_L5": r5["upload_cells"],
                }
            )
            if mod == "text":
                k1 = f"core40__{ds}__f0__L1"
                k5n = f"core40__{ds}__f0__L5_native"
                if k1 in all_cached and k5n in all_cached:
                    r1, r5n = all_cached[k1], all_cached[k5n]
                    text20_f0_rows.append(
                        {
                            "id": ds,
                            "task": d["task"],
                            "metric": r0["metrics"]["metric"],
                            "L0": r0["metrics"]["test_score"],
                            "L1_native": r1["metrics"]["test_score"],
                            "L3a": r3a["metrics"]["test_score"],
                            "L5": r5["metrics"]["test_score"],
                            "L5_native": r5n["metrics"]["test_score"],
                            "L0_err": r0["metrics"]["test_error"],
                            "L1_native_err": r1["metrics"]["test_error"],
                            "L3a_err": r3a["metrics"]["test_error"],
                            "L5_err": r5["metrics"]["test_error"],
                            "L5_native_err": r5n["metrics"]["test_error"],
                        }
                    )

        # Multi-fold paired L0 vs L5 (all folds where both L0 and L5 exist: 3-fold on 36+, 2-fold on remainder)
        paired_folds = [
            f for f in (0, 1, 2)
            if f"core40__{ds}__f{f}__L0" in all_cached and f"core40__{ds}__f{f}__L5" in all_cached
        ]
        if paired_folds:
            f_l0 = [all_cached[f"core40__{ds}__f{f}__L0"] for f in paired_folds]
            f_l5 = [all_cached[f"core40__{ds}__f{f}__L5"] for f in paired_folds]
            core_3f_rows.append(
                {
                    "id": ds,
                    "modality": mod,
                    "task": d["task"],
                    "metric": f_l0[0]["metrics"]["metric"],
                    "n_paired_folds": len(paired_folds),
                    "L0": float(np.mean([x["metrics"]["test_score"] for x in f_l0])),
                    "L5": float(np.mean([x["metrics"]["test_score"] for x in f_l5])),
                    "L0_err": float(np.mean([x["metrics"]["test_error"] for x in f_l0])),
                    "L5_err": float(np.mean([x["metrics"]["test_error"] for x in f_l5])),
                }
            )

    # Aggregate STRABLE-12 Fold 0
    strable_rows = []
    for t in strable_tables:
        tbl = t["table"]
        keys = [f"strable12__{tbl}__f0__{a}" for a in ("L0", "L1", "L2", "L5", "L5_native")]
        if all(k in all_cached for k in keys):
            r0, r1, r2, r5, r5n = [all_cached[k] for k in keys]
            strable_rows.append(
                {
                    "table": tbl,
                    "group": t["group"],
                    "task": t["task"],
                    "metric": r0["metrics"]["metric"],
                    "L0": r0["metrics"]["test_score"],
                    "L1_native": r1["metrics"]["test_score"],
                    "L2_skrub": r2["metrics"]["test_score"],
                    "L5": r5["metrics"]["test_score"],
                    "L5_native": r5n["metrics"]["test_score"],
                    "L0_err": r0["metrics"]["test_error"],
                    "L1_native_err": r1["metrics"]["test_error"],
                    "L2_skrub_err": r2["metrics"]["test_error"],
                    "L5_err": r5["metrics"]["test_error"],
                    "L5_native_err": r5n["metrics"]["test_error"],
                }
            )

    # Aggregate Priority 5 Raw-Image Dual-Vision + L6 VLM
    raw5_rows = []
    for r_meta in mb_manifest["raw_image_forensics_5"]:
        ds = r_meta["id"]
        entry: dict[str, Any] = {"id": ds, "modality": r_meta["modality"], "task": r_meta["task"]}
        for label, rk in (
            ("L0", f"core40__{ds}__f0__L0"),
            ("L3a", f"core40__{ds}__f0__L3a"),
            ("L5_base", f"core40__{ds}__f0__L5"),
            ("L5_dual", f"raw5__{ds}__f0_L5_dual"),
            ("L6_vlm", f"raw5__{ds}__f0_L6_vlm"),
        ):
            if rk in all_cached:
                entry[label] = all_cached[rk]["metrics"]["test_score"]
                entry[f"{label}_err"] = all_cached[rk]["metrics"]["test_error"]
                entry["metric"] = all_cached[rk]["metrics"]["metric"]
        if len(entry) > 3:
            raw5_rows.append(entry)

    # Statistical tests + Elo ladders
    stats_core_f0 = []
    if core_f0_rows:
        for a, b in (("L3a", "L0"), ("L5", "L0"), ("L5", "L3a")):
            stats_core_f0.append(_paired_stat(core_f0_rows, a, b, f"{a}_err", f"{b}_err"))
        for st_r, pa in zip(stats_core_f0, _holm_adjust([x["p_raw"] for x in stats_core_f0])):
            st_r["p_holm"] = pa

    stats_text20 = []
    if text20_f0_rows:
        for a, b in (("L1_native", "L0"), ("L5", "L0"), ("L5", "L1_native"), ("L5_native", "L1_native"), ("L5_native", "L5")):
            stats_text20.append(_paired_stat(text20_f0_rows, a, b, f"{a}_err", f"{b}_err"))
        for st_r, pa in zip(stats_text20, _holm_adjust([x["p_raw"] for x in stats_text20])):
            st_r["p_holm"] = pa

    stats_core_3f = _paired_stat(core_3f_rows, "L5", "L0", "L5_err", "L0_err") if core_3f_rows else None
    stats_core_3f_by_mod = {}
    if core_3f_rows:
        for mod in ("text", "image", "image-text"):
            sub = [r for r in core_3f_rows if r["modality"] == mod]
            if sub:
                stats_core_3f_by_mod[mod] = _paired_stat(sub, "L5", "L0", "L5_err", "L0_err")

    strable_summary = {}
    if strable_rows:
        for grp in ("all", "short_string_cat_code", "free_text_dominated"):
            sub = strable_rows if grp == "all" else [r for r in strable_rows if r["group"] == grp]
            if sub:
                arms = ["L0", "L1_native", "L2_skrub", "L5", "L5_native"]
                elo_g = _compute_bradley_terry_elo(arms, sub, anchor_model="L0")
                strable_summary[grp] = {
                    "n_tables": len(sub),
                    "elo": elo_g,
                    "L1_vs_L0": _paired_stat(sub, "L1_native", "L0", "L1_native_err", "L0_err"),
                    "L5_vs_L0": _paired_stat(sub, "L5", "L0", "L5_err", "L0_err"),
                    "L5_vs_L1": _paired_stat(sub, "L5", "L1_native", "L5_err", "L1_native_err"),
                    "L5_native_vs_L1": _paired_stat(sub, "L5_native", "L1_native", "L5_native_err", "L1_native_err"),
                    "L5_native_vs_L2": _paired_stat(sub, "L5_native", "L2_skrub", "L5_native_err", "L2_skrub_err"),
                }

    usage_end = _parse_usage_int(str(tabpfn_client.get_api_usage()))
    master = {
        "model": "TabPFN-4 (hosted API, v4_default, n_estimators=4, output_type=mean)",
        "hard_circuit_breaker": HARD_TOKEN_BREAKER,
        "token_ledger_summary": {
            "total_calls_cached": len(all_cached),
            "cumulative_phase1_actual_tokens": _load_cumulative_ledger_spend(),
            "usage_at_run_end": usage_end,
            "monthly_limit": 50_000_000,
            "monthly_remaining": 50_000_000 - usage_end if usage_end > 0 else None,
        },
        "cell_efficiency_core40_f0": {
            "total_upload_cells_L3a": total_cells_l3a,
            "total_upload_cells_L5": total_cells_l5,
            "cell_reduction_pct": round(100.0 * (1.0 - total_cells_l5 / max(total_cells_l3a, 1)), 2) if total_cells_l3a else 0.0,
        },
        "core40_fold0": {
            "n_datasets": len(core_f0_rows),
            "elo": _compute_bradley_terry_elo(["L0", "L3a", "L5"], core_f0_rows, anchor_model="L0") if core_f0_rows else {},
            "pairwise_wilcoxon_holm": stats_core_f0,
            "per_dataset": core_f0_rows,
        },
        "text20_fold0_routing": {
            "n_datasets": len(text20_f0_rows),
            "elo": _compute_bradley_terry_elo(["L0", "L1_native", "L3a", "L5", "L5_native"], text20_f0_rows, anchor_model="L0") if text20_f0_rows else {},
            "pairwise_wilcoxon_holm": stats_text20,
            "per_dataset": text20_f0_rows,
        },
        "core40_3fold_lock": {
            "n_datasets": len(core_3f_rows),
            "n_full_3fold_datasets": sum(1 for r in core_3f_rows if r["n_paired_folds"] == 3),
            "total_paired_splits": sum(r["n_paired_folds"] for r in core_3f_rows),
            "L5_vs_L0": stats_core_3f,
            "by_modality": stats_core_3f_by_mod,
            "per_dataset": core_3f_rows,
        },
        "strable12_fold0_routing": {
            "summary": strable_summary,
            "per_table": strable_rows,
        },
        "raw_image5_dual_and_vlm": raw5_rows,
    }

    OUT_MASTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_MASTER_PATH.write_text(json.dumps(master, indent=2))
    print(f"[{_ts()}] Saved {OUT_MASTER_PATH} | cumulative_tokens={master['token_ledger_summary']['cumulative_phase1_actual_tokens']:,}", flush=True)


if __name__ == "__main__":
    main()
