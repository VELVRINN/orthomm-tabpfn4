"""7-Beat Documentary Walkthrough Script for OrthoMM-TabPFN (Door 24, Ryan Qwen3-TTS).

Every number matches our verified Phase 0, Phase 1, and Phase 1.5 cached artifacts
(`phase0_math_proofs.json`, `phase1_tabpfn35_ablation.json`, `phase1_tabpfn4_master.json`,
`phase1_visual_forensics.json`, `token_ledger.jsonl`).
Running this script writes `docs/video_script.md` and `exports/render_tmp/script_manifest.json`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]

INSTRUCT = (
    "Calm, warm, confident male tech explainer speaking at a steady unhurried pace "
    "with natural pauses, clear articulation, and friendly energy."
)
INTRO_SILENCE_S = 0.30
OUTRO_TAIL_S = 1.35

BEATS_META: dict[int, str] = {
    1: "01 · Holly's Sorting Room",
    2: "02 · 4 Mathematical Traps",
    3: "03 · 7-Rung Ablation",
    4: "04 · 40/40 TabPFN-4 Sweep",
    5: "05 · Dual Vision & Qwen3-VL",
    6: "06 · Routing Law & Failures",
    7: "07 · Zero-Key Reproduction",
}


@dataclass(frozen=True)
class ScriptChunk:
    chunk_id: str
    beat: int
    spoken: str
    caption: str
    pause_after_s: float
    visual_kind: str  # "forensic_clip", "figure", "app_clip", "outro_card"
    visual_target: str
    lower_third_title: Optional[str] = None
    lower_third_sub: Optional[str] = None
    spotlight_mode: Optional[str] = None  # "lr_split", "quad_split", "core40_split", "blueprint_cols"
    clip_offset_s: Optional[float] = None
    chime_at_s: Optional[float] = None


SCRIPT_CHUNKS: list[ScriptChunk] = [
    # --- Beat 1: Hook — Giving Holly's Sorting Room Eyes (~26s) ---
    ScriptChunk(
        chunk_id="b1_c1",
        beat=1,
        spoken=(
            "Elf Holly's sorting room gets wish lists with photos and notes that tabular models drop. "
            "On this held-out couture listing, dropping the image makes Tab P-F-N four predict five thousand five hundred rupees on a thirty-thousand-rupee dress."
        ),
        caption="Held-out Khaadi Couture #50: Drop-MM L0 predicts 5,516 PKR on a 29,990 PKR embroidered suit.",
        pause_after_s=0.26,
        visual_kind="forensic_clip",
        visual_target="exports/render_tmp/holly_forensics_1080p.mp4",
        lower_third_title="ORTHOMM-TABPFN · ADVENT OF TABPFN-4 DOOR 24",
        lower_third_sub="Giving Holly's Sorting Room Eyes & Reading Comprehension · 57 Verified Benchmarks",
        clip_offset_s=0.0,
    ),
    ScriptChunk(
        chunk_id="b1_c2",
        beat=1,
        spoken=(
            "Ortho M-M sees the embroidery via DINO v-two saliency and reads Yarn Dyed Embroidered, "
            "landing at twenty-seven thousand four hundred sixty-four rupees—a twenty-two-thousand-rupee rescue."
        ),
        caption="OrthoMM L5 sees DINOv2 embroidery saliency + 'Yarn Dyed Embroidered' → 27,464 PKR (+21,947 rescue).",
        pause_after_s=0.62,
        visual_kind="forensic_clip",
        visual_target="exports/render_tmp/holly_forensics_1080p.mp4",
        clip_offset_s=12.0,
    ),
    # --- Beat 2: Why Naive PCA & In-Sample Probes Break TabPFN (~32s) ---
    ScriptChunk(
        chunk_id="b2_c1",
        beat=2,
        spoken=(
            "Why not append thirty P-C-A columns? We proved four traps in code. "
            "Tab P-F-N standardizes every column, whitening naive P-C-A into a simplex with zero distance correlation; Haar rotation, RoFE, restores zero point nine seven."
        ),
        caption="Trap 1 (Simplex Collapse): TabPFN col-std destroys naive PCA (r = 0.000); Haar RoFE restores r = 0.971.",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig1_math_proofs_four_pillars.png",
        lower_third_title="FOUR CONTROLLED MATHEMATICAL PROOFS",
        lower_third_sub="Simplex Collapse · Pure-Noise Leakage · FWL Residualization · Nonlinear XOR Firewall",
        spotlight_mode="quad_split",
    ),
    ScriptChunk(
        chunk_id="b2_c2",
        beat=2,
        spoken=(
            "In-sample probes leak pure noise at zero point nine six—fixed by nested out-of-fold probes with kappa parity. "
            "F-W-L residualization cuts tabular redundancy to zero point zero zero five, while group-masked k-N-N solves nonlinear manifolds inside a thirty-two-column gate."
        ),
        caption="Nested OOF + κ fixes leakage (0.96→0.08); FWL isolates unique signal (0.993); LOO k-NN solves XOR (1.000).",
        pause_after_s=0.62,
        visual_kind="figure",
        visual_target="assets/figures/fig6_orthomm_architecture_blueprint.png",
        spotlight_mode="blueprint_cols",
    ),
    # --- Beat 3: What Drives the Gain? 7-Rung Ablation on TabPFN-3.5-Fast (~30s) ---
    ScriptChunk(
        chunk_id="b3_c1",
        beat=3,
        spoken=(
            "Next, we ran a seven-rung ablation across forty MulTaBench Core datasets times three folds—one hundred twenty splits "
            "on local Tab P-F-N three-point-five fast at zero API cost."
        ),
        caption="Local TabPFN-3.5-Fast (40 Core × 3 Folds = 120 splits, 0 tokens): Friedman χ² = 135.52 (p = 1.60e-27).",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig2_tabpfn35_7rung_ablation.png",
        lower_third_title="7-RUNG CUMULATIVE ABLATION (TABPFN-3.5-FAST)",
        lower_third_sub="120 Splits · Zero Hosted API Tokens · 119/120 Gate Accepts · 0/40 Negative Transfer",
        spotlight_mode="lr_split",
    ),
    ScriptChunk(
        chunk_id="b3_c2",
        beat=3,
        spoken=(
            "Ortho M-M sweeps forty wins and zero losses over Drop-M-M, Friedman p one point six times ten to the minus twenty-seven—"
            "beating thirty-P-C-A twenty-three to seventeen and skrub twenty-five to four using sixty-nine percent fewer columns."
        ),
        caption="L5 beats 30-PCA (23W/17L) & skrub (25W/4L) using 69.3% fewer multimodal cols (11.3 vs. 36.8).",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab2_core40",
        clip_offset_s=13.0,
    ),
    # --- Beat 4: Full 40-Dataset Hosted TabPFN-4 Sweep (~28s) ---
    ScriptChunk(
        chunk_id="b4_c1",
        beat=4,
        spoken=(
            "On hosted Tab P-F-N four across all one hundred twenty paired splits, Ortho M-M L-five sweeps forty wins, zero ties, and zero losses—"
            "cutting median error by twenty-five point nine percent."
        ),
        caption="Hosted TabPFN-4 (40 × 3 = 120 paired splits): 40W / 0T / 0L (+25.88% med err cut, p < 1e-11).",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig3_tabpfn4_core40_master.png",
        lower_third_title="HOSTED TABPFN-4 FULL CORE-40 SWEEP",
        lower_third_sub="40W / 0T / 0L (100% Win Rate) · Image +30.9% · Text +25.6% · Image-Text +20.2%",
        spotlight_mode="core40_split",
        chime_at_s=4.5,
    ),
    ScriptChunk(
        chunk_id="b4_c2",
        beat=4,
        spoken=(
            "Every modality wins one hundred percent of datasets—images cut error thirty-one percent, text twenty-six, image-text twenty—"
            "while uploading forty-three point four percent fewer table cells than naive thirty-P-C-A."
        ),
        caption="100% win rate in every modality while cutting TabPFN-4 API upload cells −43.4% (13.18M vs 23.27M).",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab2_core40",
        clip_offset_s=0.5,
    ),
    # --- Beat 5: Dual Open Vision (DINOv2 + SigLIP) & Qwen3-VL-4B (~28s) ---
    ScriptChunk(
        chunk_id="b5_c1",
        beat=5,
        spoken=(
            "On five raw-image benchmarks, DINO v-two leads mango mass and PetFinder; Sig-LIP leads Amazon and couture. "
            "Fusing both beats thirty-P-C-A and base embeddings five out of five times on Tab P-F-N four."
        ),
        caption="Hosted TabPFN-4 Raw Images: L5-Dual (DINOv2 + SigLIP + z_align) beats BOTH 30-PCA & L5-Base 5 / 5.",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig5_dual_vision_and_vlm_l6.png",
        lower_third_title="DUAL OPEN VISION & ZERO-SHOT QWEN3-VL-4B (L6)",
        lower_third_sub="Geometry (DINOv2-reg) + Semantics (SigLIP-224) + Structured VLM Attributes",
        spotlight_mode="lr_split",
    ),
    ScriptChunk(
        chunk_id="b5_c2",
        beat=5,
        spoken=(
            "Zero-shot Qwen three V-L four-B adds another forty-two rupees on Khaadi and improves Flower Bouquets log-loss, "
            "while honestly tying continuous mango mass."
        ),
        caption="L6 (+Qwen3-VL-4B) improves 2/3 on TabPFN-4 (Khaadi 1459.8 PKR, Flower 1.3789 LL) & ties Mango (0.0387).",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab3_routing_vision",
        clip_offset_s=11.0,
    ),
    # --- Beat 6: The Honest Routing Law & Real Failures (~32s) ---
    ScriptChunk(
        chunk_id="b6_c1",
        beat=6,
        spoken=(
            "Equally important is where external embeddings do not win. On hosted Tab P-F-N four text tables, "
            "native text beats external embeddings nineteen to one, and adding B-G-E to short STRABLE codes hurts zero to six. "
            "Route hosted text to native, and use Ortho M-M Dual for images and local models."
        ),
        caption="Routing Law: Hosted text-only/codes → L1 Native (19W/1L; +BGE hurts codes 0W/6L); Images/Local → OrthoMM.",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig4_native_text_routing_law.png",
        lower_third_title="HONEST ROUTING LAW & VISUAL FAILURE FORENSICS",
        lower_third_sub="Native Text vs. External LM (Text-20 + STRABLE-12) · Held-Out Failure Cards",
        spotlight_mode="lr_split",
    ),
    ScriptChunk(
        chunk_id="b6_c2",
        beat=6,
        spoken=(
            "Visual forensics also reveals real failures: on Amazon row two-oh-five, a yellow Only From Audible badge tricks DINO v-two into a visual shortcut, "
            "and on PetFinder a single-puppy photo hides a three-pup bonded group."
        ),
        caption="Honest Failures: Amazon #205 Audible badge shortcut (3.1→1.7 vs 3.6); PetFinder #4571 single-pup crop.",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab1_forensics",
        clip_offset_s=0.5,
    ),
    # --- Beat 7: One-Command Zero-Key Reproduction (~20s) ---
    ScriptChunk(
        chunk_id="b7_c1",
        beat=7,
        spoken=(
            "All three hundred eighty-eight Tab P-F-N four calls are audited at four point nine eight million tokens in a repo under ten megabytes. "
            "Run make dashboard for Holly's Sorting Room, or make verify offline—with zero API keys."
        ),
        caption="388 audited TabPFN-4 calls (4.98M tokens) · make dashboard & make verify run offline with 0 API keys.",
        pause_after_s=OUTRO_TAIL_S,
        visual_kind="outro_card",
        visual_target="outro_card",
        lower_third_title="ZERO-KEY REPRODUCIBILITY · DOOR 24",
        lower_third_sub="OMP_NUM_THREADS=1 make verify · make dashboard · Built with PriorLabs-TabPFN",
    ),
]


def export_script_artifacts() -> dict:
    total_words = sum(len(c.spoken.split()) for c in SCRIPT_CHUNKS)
    total_pauses = INTRO_SILENCE_S + sum(c.pause_after_s for c in SCRIPT_CHUNKS)
    est_s_135 = total_words / (135.0 / 60.0) + total_pauses

    manifest = {
        "door": 24,
        "title": "OrthoMM-TabPFN — Leak-Free Orthogonal Multimodal Compression & Smart Modality Routing",
        "speaker": "Ryan",
        "instruct": INSTRUCT,
        "intro_silence_s": INTRO_SILENCE_S,
        "outro_tail_s": OUTRO_TAIL_S,
        "total_words": total_words,
        "total_pauses_s": round(total_pauses, 2),
        "est_duration_135wpm_s": round(est_s_135, 1),
        "beats_meta": BEATS_META,
        "chunks": [asdict(c) for c in SCRIPT_CHUNKS],
    }

    tmp_dir = ROOT / "exports" / "render_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "script_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Door 24 Documentary Walkthrough Script — `OrthoMM-TabPFN` (Speaker: `Ryan`)",
        "",
        f"- **Voice:** `Qwen3-TTS-12Hz-1.7B-CustomVoice` (`Ryan`)",
        f"- **Instruct:** `{INSTRUCT}`",
        f"- **Total Spoken Words:** `{total_words}` words across `{len(SCRIPT_CHUNKS)}` chunks (`7` beats)",
        f"- **Estimated Runtime (~135 WPM + pauses):** `~{est_s_135:.1f}s` (`{int(est_s_135)//60}:{int(est_s_135)%60:02d}`)",
        "",
        "---",
        "",
    ]
    cur_beat = None
    for c in SCRIPT_CHUNKS:
        if c.beat != cur_beat:
            cur_beat = c.beat
            lines.append(f"## {BEATS_META[c.beat]}")
            lines.append("")
        lines.append(f"### `{c.chunk_id}` (`{c.visual_kind}` → `{c.visual_target}`)")
        lines.append(f"- **Spoken:** {c.spoken}")
        lines.append(f"- **Caption:** `{c.caption}`")
        lines.append(f"- **Pause After:** `{c.pause_after_s:.2f}s`")
        lines.append("")

    (docs_dir / "video_script.md").write_text("\n".join(lines))
    return manifest


if __name__ == "__main__":
    m = export_script_artifacts()
    print(
        f"Exported Door 24 script: {m['total_words']} words, {len(m['chunks'])} chunks, "
        f"est ~{m['est_duration_135wpm_s']}s -> docs/video_script.md & exports/render_tmp/script_manifest.json"
    )
