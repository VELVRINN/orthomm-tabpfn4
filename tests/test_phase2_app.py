"""Phase 2 Packaging & Headless Streamlit AppTest Verification (0 API tokens)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "assets" / "figures"
FORENSICS_DIR = ROOT / "assets" / "forensics"
GIF_PATH = ROOT / "assets" / "clips" / "holly_what_tabpfn_sees.gif"
APP_PATH = ROOT / "app" / "holly_sorting_room.py"
EVAL_DIR = ROOT / "results" / "eval"


def test_six_publication_figures_valid() -> None:
    expected = [
        "fig1_math_proofs_four_pillars.png",
        "fig2_tabpfn35_7rung_ablation.png",
        "fig3_tabpfn4_core40_master.png",
        "fig4_native_text_routing_law.png",
        "fig5_dual_vision_and_vlm_l6.png",
        "fig6_orthomm_architecture_blueprint.png",
    ]
    for name in expected:
        p = FIG_DIR / name
        assert p.exists(), f"Missing figure: {p}"
        assert p.stat().st_size > 100 * 1024, f"Figure too small: {p}"
        with Image.open(p) as im:
            assert im.format == "PNG"
            assert im.width >= 2000 and im.height >= 1000


def test_hero_gif_and_ten_forensic_cards() -> None:
    assert GIF_PATH.exists(), f"Missing hero GIF: {GIF_PATH}"
    assert GIF_PATH.stat().st_size < int(1.8 * 1024 * 1024), f"Hero GIF exceeds 1.8 MB: {GIF_PATH.stat().st_size}"
    with Image.open(GIF_PATH) as im:
        assert im.format == "GIF"
        assert im.size == (960, 420)

    cards = sorted(FORENSICS_DIR.glob("card_*.png"))
    assert len(cards) == 10, f"Expected 10 forensic cards, got {len(cards)}"
    for c in cards:
        assert c.stat().st_size < 150 * 1024, f"Forensic card exceeds 150 KB: {c.name}"
        with Image.open(c) as im:
            assert im.format == "PNG"


def test_youtube_thumbnail_valid() -> None:
    thumb = ROOT / "assets" / "thumbnail_door24.png"
    assert thumb.exists(), f"Missing thumbnail: {thumb}"
    assert thumb.stat().st_size < 2_000_000, f"Thumbnail exceeds 2 MB: {thumb.stat().st_size}"
    with Image.open(thumb) as im:
        assert im.format == "PNG"
        assert im.size == (1280, 720)


def test_phase15_master_coverage_and_dual_wins() -> None:
    m = json.loads((EVAL_DIR / "phase1_tabpfn4_master.json").read_text())
    assert m["core40_3fold_lock"]["total_paired_splits"] == 120
    assert m["core40_3fold_lock"]["L5_vs_L0"]["wins"] == 40
    assert m["core40_3fold_lock"]["L5_vs_L0"]["losses"] == 0
    assert m["token_ledger_summary"]["cumulative_phase1_actual_tokens"] <= 5_050_000

    raw5 = m["raw_image5_dual_and_vlm"]
    assert len(raw5) == 5
    for r in raw5:
        assert r["L5_dual_err"] < r["L3a_err"], f"Expected L5-Dual < L3a on {r['id']}"
        assert r["L5_dual_err"] < r["L5_base_err"], f"Expected L5-Dual < L5-Base on {r['id']}"


def test_app_ast_hygiene_zero_api_or_raw_cache() -> None:
    src = APP_PATH.read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "tabpfn_client" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "tabpfn_client" not in (node.module or "")
    assert "use_container_width" not in src, "Deprecated use_container_width found in app!"
    assert "data/raw" not in src and "data/multabench_cache" not in src and "data/strable_cache" not in src


def test_headless_streamlit_apptest_all_four_tabs() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=25)
    at.run()
    assert not at.exception, f"Initial render raised: {at.exception}"

    # Tab 1: switch forensic filter to Honest Failures
    at.radio(key="forensic_kind_radio").set_value("Honest Failures (4)").run()
    assert not at.exception

    # Tab 2: switch to Local TabPFN-3.5-Fast & filter modality
    at.radio(key="bench_engine_radio").set_value("Local TabPFN-3.5-Fast (7-Rung Ablation)").run()
    assert not at.exception
    at.selectbox(key="bench_mod_sel").set_value("image-text").run()
    assert not at.exception

    # Tab 3: switch routing scope to Short Codes & vision engine to TabPFN-3.5-Fast
    at.selectbox(key="routing_scope_sel").set_value("STRABLE Short Codes (N=6)").run()
    assert not at.exception
    at.radio(key="vision_engine_radio").set_value("Local TabPFN-3.5-Fast (Dual Beats Single 4/5)").run()
    assert not at.exception

    # Tab 4: move live Adaptive Budget sliders & filter token ledger
    at.slider(key="budget_n_slider").set_value(250).run()
    assert not at.exception
    at.slider(key="budget_p_slider").set_value(24).run()
    assert not at.exception
    at.selectbox(key="ledger_scope_sel").set_value("raw5").run()
    assert not at.exception
