"""Promote and visually polish all 10 held-out forensic cards into assets/forensics/ (< 120 KB each).

Crops the exact crisp 277x277 photo and DINOv2 probe saliency overlay panels from
results/eval/forensic_cards/*.png and re-renders the dark-slate layout with wider
horizontal padding (zero y-tick / panel overlap) and clean multi-line wrapping for
Layer 4 causal text phrases (zero right-edge clipping).
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC_CARDS_DIR = ROOT / "results" / "eval" / "forensic_cards"
DST_CARDS_DIR = ROOT / "assets" / "forensics"
FORENSICS_JSON = ROOT / "results" / "eval" / "phase1_visual_forensics.json"

# Exact interior pixel boxes (trimmed 20px on right to exclude source y-tick bleed)
PHOTO_BOX = (37, 122, 294, 399)
SALIENCY_BOX = (377, 122, 634, 399)


def _polish_one_card(card: dict) -> int:
    src_path = SRC_CARDS_DIR / card["filename"]
    dst_path = DST_CARDS_DIR / card["filename"]
    with Image.open(src_path) as raw_im:
        rgb = raw_im.convert("RGB")
        photo_crop = rgb.crop(PHOTO_BOX)
        sal_crop = rgb.crop(SALIENCY_BOX)

    is_rescue = card["kind"] == "rescue"
    accent = "#10B981" if is_rescue else "#F43F5E"
    bg = "#0B1220"
    panel = "#111C33"
    fg = "#F8FAFC"
    muted = "#94A3B8"

    fig = plt.figure(figsize=(11.2, 4.6), dpi=110, facecolor=bg)
    # Explicit non-overlapping panel axes so y-tick labels have plenty of breathing room!
    ax1 = fig.add_axes([0.025, 0.11, 0.235, 0.65], facecolor=panel)
    ax2 = fig.add_axes([0.280, 0.11, 0.235, 0.65], facecolor=panel)
    ax3 = fig.add_axes([0.615, 0.45, 0.360, 0.31], facecolor=panel)
    ax4 = fig.add_axes([0.550, 0.08, 0.425, 0.28], facecolor=panel)

    badge = "RESCUE" if is_rescue else "HONEST FAILURE"
    fig.text(
        0.025,
        0.935,
        f"[{badge}]  {card['dataset']}  ·  Test Row #{card['test_idx']}  |  {card['flip_headline']}",
        color=accent,
        fontsize=11.5,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.025,
        0.868,
        f"Layer 1 Error Flip: {card['layer1_summary']}   |   SigLIP z_align: {card['z_align_str']}   |   Placeholder s_max: {card['s_max']:.3f}",
        color=muted,
        fontsize=8.6,
        ha="left",
        va="top",
    )

    # Panel 1: Held-out photo
    ax1.imshow(photo_crop)
    ax1.set_title("Held-Out Photo", color=fg, fontsize=9.8, fontweight="bold", pad=6)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor(accent)
        sp.set_linewidth(1.8)

    # Panel 2: DINOv2 probe saliency overlay
    ax2.imshow(sal_crop)
    ax2.set_title("Layer 4: DINOv2 Probe Saliency <w, h_p>", color=fg, fontsize=9.8, fontweight="bold", pad=6)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#38BDF8")
        sp.set_linewidth(1.5)

    # Panel 3: Layer 2 grouped modality attribution
    attrib = card["layer2_modality_attribution"]
    names = list(attrib.keys())
    vals = [attrib[k] for k in names]
    colors = ["#10B981" if v >= 0 else "#F43F5E" for v in vals]
    y_pos = np.arange(len(names))
    ax3.barh(y_pos, vals, color=colors, height=0.62)
    ax3.axvline(0.0, color=muted, lw=0.9, ls="--")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(names, color=fg, fontsize=8.3, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_title("Layer 2: Grouped Modality Attribution (+ helps)", color=fg, fontsize=9.2, fontweight="bold", pad=5)
    ax3.tick_params(axis="x", colors=muted, labelsize=7.6)
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax3.spines[sp].set_color("#334155")

    # Panel 4: Layer 3 retrieval shift + wrapped Layer 4 causal phrase / visual note
    ax4.set_xticks([])
    ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.0)

    # Strip non-BMP emoji cleanly so monospace font renders crisply with zero missing glyph boxes
    note_clean = "".join(ch for ch in str(card["layer4_note"]) if ord(ch) < 0x10000)
    wrapped_note = textwrap.fill(note_clean, width=54, subsequent_indent="    ")
    lines = [
        "Layer 3 Retrieval Shift (Top-3 Train Neighbors):",
        f"  L0 (Tab): {card['layer3_l0_neighbors']}",
        f"  L5 (MM):  {card['layer3_l5_neighbors']}",
        "Layer 4 Causal Phrase / Visual Cue:",
        f"  {wrapped_note}",
    ]
    ax4.text(
        0.025,
        0.92,
        "\n".join(lines),
        color=fg,
        fontsize=7.9,
        va="top",
        ha="left",
        family="monospace",
        linespacing=1.35,
    )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = dst_path.with_suffix(".raw.png")
    fig.savefig(tmp_raw, dpi=110, facecolor=bg)
    plt.close(fig)
    with Image.open(tmp_raw) as im_c:
        im_q = im_c.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        im_q.save(dst_path, format="PNG", optimize=True)
    tmp_raw.unlink(missing_ok=True)
    return int(dst_path.stat().st_size)


def main() -> None:
    data = json.loads(FORENSICS_JSON.read_text())
    sizes = []
    for card in data["forensic_cards_10"]:
        sz = _polish_one_card(card)
        sizes.append((card["filename"], sz))
        assert sz < 120_000, f"Polished card {card['filename']} exceeded 120 KB ({sz} bytes)"
    print(f"Polished {len(sizes)} forensic cards into {DST_CARDS_DIR}:")
    for fn, sz in sizes:
        print(f"  {fn:56s} {sz/1024:6.1f} KB")


if __name__ == "__main__":
    main()
