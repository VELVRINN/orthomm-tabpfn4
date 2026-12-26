"""Phase 0 verification suite for OrthoMM-TabPFN (Door 24, 0 paid TabPFN API tokens)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
from PIL import Image

from orthomm import (
    OrthoMMCompressor,
    classify_text_column_regime,
    compute_adaptive_budget,
    detect_placeholder_cluster,
    extract_image_quality_stats,
    nadeau_bengio_corrected_se,
    rank_cross_modal_mismatches,
)

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "eval"
MANIFEST_DIR = ROOT / "results" / "data_manifest"


def test_phase0_math_proofs_verified() -> None:
    p = EVAL_DIR / "phase0_math_proofs.json"
    assert p.exists(), "Run src/verify_math_proofs.py first"
    data = json.loads(p.read_text())

    # Proof 1: RoFE simplex collapse
    p1 = data["proof1_rofe_simplex_collapse"]
    assert p1["k59_naive_r"] < 0.05, f"Expected Naive PCA collapse at k=59, got {p1['k59_naive_r']}"
    assert p1["k59_rofe_r"] > 0.94, f"Expected RoFE r > 0.94 at k=59, got {p1['k59_rofe_r']}"

    # Proof 2: Nested OOF firewall + kappa variance matching + batch-size-1 invariance
    p2 = data["proof2_nested_oof_leakage_and_kappa"]
    for key in ("N_200", "N_1000"):
        rec = p2[key]
        assert rec["insample_ridge_abs_r"] > 0.65
        assert rec["unnested_lighttar_abs_r"] > 0.65
        assert rec["nested_oof_direct_abs_r"] < 0.12
        assert rec["nested_oof_pls_abs_r"] < 0.12
        assert 0.90 <= rec["std_ratio_direct_with_kappa"] <= 1.10
        assert 0.90 <= rec["std_ratio_pls_with_kappa"] <= 1.10
        assert rec["batch_size_1_max_abs_diff"] < 1e-6

    # Proof 3: FWL Double-Residualization on regression & binary
    p3 = data["proof3_fwl_double_residualization"]
    for task_k in ("regression", "binary"):
        rec = p3[task_k]
        assert rec["direct_oof_tab_redundancy_abs_r"] > 0.70
        assert rec["fwl_oof_tab_redundancy_abs_r"] < 0.15
        assert rec["fwl_oof_unique_signal_abs_r"] > 0.90

    # Proof 4: Antipodal XOR + zero group leakage
    p4 = data["proof4_antipodal_nonlinear_and_group_firewall"]
    assert p4["logreg_test_auc"] < 0.65
    assert p4["loo_knn_oof_auc"] > 0.98
    assert p4["loo_knn_test_auc"] > 0.98
    assert p4["group_leak_unmasked_auc"] > 0.95
    assert p4["group_leak_masked_auc"] < 0.60


def test_orthomm_compressor_end_to_end_binary_multiclass_regression() -> None:
    # Verify fit_transform signature strictly never accepts y_te
    sig = inspect.signature(OrthoMMCompressor.fit_transform)
    assert "y_te" not in sig.parameters and "y_test" not in sig.parameters

    rng = np.random.default_rng(123)
    n_tr, n_te, p_tab, d = 160, 40, 8, 64
    X_tab_tr = rng.normal(size=(n_tr, p_tab)).astype(np.float32)
    X_tab_te = rng.normal(size=(n_te, p_tab)).astype(np.float32)
    groups_tr = np.repeat(np.arange(n_tr // 2), 2)

    # Strong unique multimodal signal in E_img + E_txt + raw_texts
    z_sig_tr = rng.normal(size=n_tr)
    z_sig_te = rng.normal(size=n_te)
    v = rng.normal(size=d)
    v /= np.linalg.norm(v)
    E_img_tr = (2.0 * np.outer(z_sig_tr, v) + 0.15 * rng.normal(size=(n_tr, d))).astype(np.float32)
    E_img_te = (2.0 * np.outer(z_sig_te, v) + 0.15 * rng.normal(size=(n_te, d))).astype(np.float32)
    E_txt_tr = (1.5 * np.outer(z_sig_tr, v) + 0.20 * rng.normal(size=(n_tr, d))).astype(np.float32)
    E_txt_te = (1.5 * np.outer(z_sig_te, v) + 0.20 * rng.normal(size=(n_te, d))).astype(np.float32)
    raw_tr = [f"high quality item review {i}" if s > 0 else f"poor broken defective {i}" for i, s in enumerate(z_sig_tr)]
    raw_te = [f"high quality item review {i}" if s > 0 else f"poor broken defective {i}" for i, s in enumerate(z_sig_te)]

    y_reg = (X_tab_tr[:, 0] + 2.5 * z_sig_tr + 0.1 * rng.normal(size=n_tr)).astype(np.float32)
    y_bin = (y_reg > np.median(y_reg)).astype(np.int64)
    # 8-class multiclass (C > 6 exercises RoFE-PCA(3) compression of OOF log-odds + FWL)
    edges = np.quantile(y_reg, np.linspace(0, 1, 9)[1:-1])
    y_mc = np.digitize(y_reg, edges).astype(np.int64)
    assert len(np.unique(y_mc)) == 8

    for task, y_tr in (("binary", y_bin), ("multiclass", y_mc), ("regression", y_reg)):
        budget = compute_adaptive_budget(n_train=n_tr, p_tab=p_tab, task=task, n_classes=8 if task == "multiclass" else 2)
        assert 4 <= budget["k_total"] <= 32
        for mode in ("L0", "L2", "L3a", "L3b", "L4", "L5"):
            comp = OrthoMMCompressor(mode=mode, task=task, seed=42, n_splits=4)
            Xtr_o, Xte_o, rep = comp.fit_transform(
                X_tab_tr,
                X_tab_te,
                y_tr,
                E_img_tr=E_img_tr,
                E_img_te=E_img_te,
                E_txt_tr=E_txt_tr,
                E_txt_te=E_txt_te,
                raw_texts_tr=raw_tr,
                raw_texts_te=raw_te,
                groups_tr=groups_tr if task == "binary" else None,
            )
            assert Xtr_o.shape[0] == n_tr and Xte_o.shape[0] == n_te
            assert Xtr_o.shape[1] == Xte_o.shape[1]
            assert np.isfinite(Xtr_o).all() and np.isfinite(Xte_o).all()
            if mode == "L0":
                assert rep["n_mm_cols"] == 0 and Xtr_o.shape[1] == p_tab
            elif mode in ("L3b", "L4", "L5"):
                assert rep["n_mm_cols"] <= budget["k_total"] <= 32
            if mode == "L5":
                assert rep["stage3_gate"]["passed"] is True, f"L5 gate should pass strong signal on {task}"

    # Verify L5 Nadeau-Bengio gate rejects pure noise multimodal embeddings
    E_noise_tr = rng.normal(size=(n_tr, d)).astype(np.float32)
    E_noise_te = rng.normal(size=(n_te, d)).astype(np.float32)
    y_pure_tab = (2.0 * X_tab_tr[:, 0] - 1.5 * X_tab_tr[:, 1] + 0.1 * rng.normal(size=n_tr)).astype(np.float32)
    comp_noise = OrthoMMCompressor(mode="L5", task="regression", seed=42, n_splits=5)
    Xtr_n, Xte_n, rep_n = comp_noise.fit_transform(X_tab_tr, X_tab_te, y_pure_tab, E_img_tr=E_noise_tr, E_img_te=E_noise_te)
    assert rep_n["stage3_gate"]["passed"] is False
    assert rep_n["n_mm_cols"] == 0 and Xtr_n.shape[1] == p_tab and Xte_n.shape[1] == p_tab


def test_forensics_helpers_and_stage1_gates(tmp_path: Path) -> None:
    dirty = ["Red", "Blue", "Green", "Yellow"] * 50
    free = ["This handcrafted ceramic vase arrived safely packaged with detailed floral accents and rich glaze."] * 50
    assert classify_text_column_regime(dirty)["recommend_char_ngram"] is True
    assert classify_text_column_regime(free)["regime"] == "free_text"

    rng = np.random.default_rng(7)
    base_vec = rng.normal(size=(1, 32))
    E_ph = np.vstack([np.repeat(base_vec, 60, axis=0), rng.normal(size=(40, 32))])
    ph = detect_placeholder_cluster(E_ph)
    assert ph["is_placeholder_dominated"] is True and ph["placeholder_frac"] > 0.55

    se = nadeau_bengio_corrected_se(np.array([0.02, 0.03, 0.01, 0.025, 0.015]), 800, 200)
    assert se > 0.0

    # Image quality helper on a synthetic temp image
    img_path = tmp_path / "sample.png"
    arr = (rng.integers(0, 255, size=(64, 96, 3), dtype=np.uint8))
    Image.fromarray(arr).save(img_path)
    q = extract_image_quality_stats(img_path)
    assert q["exists"] == 1.0 and q["width"] == 96.0 and q["height"] == 64.0 and q["sharpness"] > 0.0

    mm = rank_cross_modal_mismatches(rng.normal(size=(30, 16)), rng.normal(size=(30, 16)), top_k=5)
    assert len(mm["lowest_indices"]) == 5 and len(mm["highest_indices"]) == 5


def test_manifests_and_zero_token_preflight_schemas() -> None:
    mb_path = MANIFEST_DIR / "multabench_core40_manifest.json"
    st_path = MANIFEST_DIR / "strable_12_manifest.json"
    pf_path = EVAL_DIR / "phase0_token_preflight.json"
    assert mb_path.exists() and st_path.exists() and pf_path.exists()

    mb = json.loads(mb_path.read_text())
    assert mb["n_datasets"] == 40
    assert mb["modality_counts"] == {"text": 20, "image": 11, "image-text": 9}
    assert len(mb["raw_image_forensics_5"]) == 5

    st = json.loads(st_path.read_text())
    assert st["n_selected"] == 12
    assert st["group_counts"]["short_string_cat_code"] == 6
    assert st["group_counts"]["free_text_dominated"] == 6
    assert all(t["n_rows"] <= 15000 for t in st["tables"])

    pf = json.loads(pf_path.read_text())
    assert pf["token_delta_verified"] == 0
    assert pf["usage_before"] == pf["usage_after"]
    assert len(pf["multabench_core40_per_dataset"]) == 40
    assert len(pf["strable12_per_table"]) == 12
    for k, v in pf["totals"].items():
        assert isinstance(v, int) and v > 0, f"Invalid preflight total {k}={v}"
