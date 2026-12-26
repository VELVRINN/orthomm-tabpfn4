"""Phase 1 verification suite for OrthoMM-TabPFN (Door 24, 0 paid TabPFN tokens during pytest)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "eval"
CARDS_DIR = EVAL_DIR / "forensic_cards"


def test_phase1_tabpfn35_ablation_schema_and_coverage() -> None:
    p = EVAL_DIR / "phase1_tabpfn35_ablation.json"
    assert p.exists(), f"Missing {p}"
    data = json.loads(p.read_text())

    assert data["api_tokens_spent"] == 0
    assert data["n_datasets"] == 40
    assert data["total_splits"] == 120
    assert len(data["per_dataset_3fold_means"]) == 40
    assert len(data["strable12_tabpfn35_ref"]) == 12

    for row in data["per_dataset_3fold_means"]:
        for rung in ("L0", "L3a", "L3b", "L4", "L4_full", "L5"):
            assert np.isfinite(row[f"{rung}_score"]), f"Non-finite {rung} on {row['id']}"
            assert np.isfinite(row[f"{rung}_err"]), f"Non-finite {rung}_err on {row['id']}"

    assert np.isfinite(data["friedman_6rungs"]["statistic"])
    assert 0.0 <= data["friedman_6rungs"]["p_value"] <= 1.0
    for pr in data["pairwise_wilcoxon_holm"]:
        assert 0.0 <= pr["p_raw"] <= pr["p_holm"] <= 1.0
        assert pr["wins"] + pr["ties"] + pr["losses"] == 40

    gt = data["gate_and_negative_transfer"]
    assert gt["total_folds"] == 120
    assert 0 <= gt["gate_rejected_folds"] <= 120


def test_phase1_visual_forensics_and_10_cards() -> None:
    p = EVAL_DIR / "phase1_visual_forensics.json"
    assert p.exists(), f"Missing {p}"
    data = json.loads(p.read_text())

    assert data["api_tokens_spent"] == 0
    assert len(data["dual_vision_complementarity_5"]) == 5
    for row in data["dual_vision_complementarity_5"]:
        assert row["dino_rows_per_sec"] > 0 and row["siglip_rows_per_sec"] > 0
        for col in ("L0_score", "DINOv2_score", "SigLIP_score", "L5_Dual_score"):
            assert np.isfinite(row[col]), f"Non-finite {col} on {row['id']}"

    assert len(data["vlm_l6_compact_3"]) == 3
    cards = data["forensic_cards_10"]
    assert len(cards) == 10
    assert sum(1 for c in cards if c["kind"] == "rescue") == 6
    assert sum(1 for c in cards if c["kind"] == "failure") == 4

    for c in cards:
        cp = CARDS_DIR / c["filename"]
        assert cp.exists(), f"Missing forensic PNG card: {cp}"
        raw = cp.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {cp}"
        assert len(raw) < 150_000, f"Card exceeds 150 KB budget ({len(raw)} bytes): {cp}"


def test_phase1_tabpfn4_master_and_token_ledger() -> None:
    master_p = EVAL_DIR / "phase1_tabpfn4_master.json"
    ledger_p = EVAL_DIR / "token_ledger.jsonl"
    assert master_p.exists(), f"Missing {master_p}"
    assert ledger_p.exists(), f"Missing {ledger_p}"

    master = json.loads(master_p.read_text())
    assert master["core40_fold0"]["n_datasets"] == 40
    assert master["core40_3fold_lock"]["n_datasets"] == 40
    assert master["text20_fold0_routing"]["n_datasets"] == 20
    assert len(master["strable12_fold0_routing"]["per_table"]) == 12
    assert len(master["raw_image5_dual_and_vlm"]) == 5

    for row in master["core40_3fold_lock"]["per_dataset"]:
        assert np.isfinite(row["L0"]) and np.isfinite(row["L5"])

    for pr in master["core40_fold0"]["pairwise_wilcoxon_holm"]:
        assert 0.0 <= pr["p_raw"] <= pr["p_holm"] <= 1.0
        assert pr["wins"] + pr["ties"] + pr["losses"] == 40

    # Verify exact 120/120 Core-40 lock and token ledger sum strictly <= 5,050,000 hard breaker
    assert master["core40_3fold_lock"]["n_full_3fold_datasets"] == 40
    assert master["core40_3fold_lock"]["total_paired_splits"] == 120
    lines = [json.loads(ln) for ln in ledger_p.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 380
    total_actual = sum(int(r["actual_delta_tokens"]) for r in lines)
    assert total_actual <= 5_050_000, f"Exceeded 5.05M hard token breaker: {total_actual:,}"
    assert master["token_ledger_summary"]["cumulative_phase1_actual_tokens"] == total_actual
