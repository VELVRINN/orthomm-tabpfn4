"""Build looping hero forensic GIF (assets/clips/holly_what_tabpfn_sees.gif, 960x420, < 1.8 MB).

Cycles cleanly through 4 real held-out forensic stories from assets/forensics/:
  1. Khaadi Couture Rescue (True 29,990 | L0 5,516 -> L5 27,464 PKR)
  2. Mango Mass Geometric Rescue (|err| 0.22 -> 0.06 kg)
  3. PetFinder Adoption Rescue (p(c7) 0.00 -> 0.43, neighbors c0 -> c7)
  4. Honest Failure — Amazon #205 Audible Shortcut ("ONLY FROM audible" yellow badge)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CARDS_DIR = ROOT / "assets" / "forensics"
OUT_GIF = ROOT / "assets" / "clips" / "holly_what_tabpfn_sees.gif"
PREVIEW_DIR = ROOT / "exports" / "render_tmp_gif"

W, H = 960, 420
SLIDES = [
    (
        "card_05_rescue_reg_image_khaadi_clothes_r50.png",
        "1 / 4  ·  KHAADI COUTURE RESCUE  (−21,947 PKR Error via Embroidery Photo + Text)",
        "#10B981",
    ),
    (
        "card_07_rescue_reg_image_mango_mass_r30.png",
        "2 / 4  ·  MANGO MASS GEOMETRIC RESCUE  (|err| 0.22 -> 0.06 kg via DINOv2 Contour)",
        "#10B981",
    ),
    (
        "card_01_rescue_mul_image_petfinder_r967.png",
        "3 / 4  ·  PETFINDER ADOPTION RESCUE  (p(c7) 0.00 -> 0.43 · Neighbors c0 -> c7)",
        "#10B981",
    ),
    (
        "card_10_failure_reg_image_amazon_best_seller_r205.png",
        "4 / 4  ·  HONEST FAILURE  (Amazon #205: Yellow 'ONLY FROM audible' Badge Shortcut)",
        "#F43F5E",
    ),
]


def _make_slide(card_fname: str, banner_text: str, accent_hex: str, slide_idx: int) -> Image.Image:
    canvas = Image.new("RGB", (W, H), (11, 18, 32))
    draw = ImageDraw.Draw(canvas)

    # Top sleek banner bar
    r = int(accent_hex[1:3], 16)
    g = int(accent_hex[3:5], 16)
    b = int(accent_hex[5:7], 16)
    draw.rectangle([(0, 0), (W, 38)], fill=(17, 28, 51))
    draw.rectangle([(0, 36), (W, 38)], fill=(r, g, b))

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    draw.text((16, 10), f"HOLLY'S SORTING ROOM  |  {banner_text}", fill=(248, 250, 252), font=font)

    # Fit polished forensic card cleanly into 960 x 374 area
    with Image.open(CARDS_DIR / card_fname) as card_im:
        c_rgb = card_im.convert("RGB")
        target_w, target_h = W - 16, H - 48
        scale = min(target_w / c_rgb.width, target_h / c_rgb.height)
        nw, nh = int(round(c_rgb.width * scale)), int(round(c_rgb.height * scale))
        resized = c_rgb.resize((nw, nh), resample=Image.LANCZOS)
        x0 = (W - nw) // 2
        y0 = 42 + (target_h - nh) // 2
        canvas.paste(resized, (x0, y0))

    # Bottom progress dots
    seg_w = W // 4
    draw.rectangle([(0, H - 4), (W, H)], fill=(30, 41, 59))
    draw.rectangle([(slide_idx * seg_w, H - 4), ((slide_idx + 1) * seg_w, H)], fill=(r, g, b))
    return canvas


def main() -> None:
    base_slides = [_make_slide(fn, txt, col, i) for i, (fn, txt, col) in enumerate(SLIDES)]

    # Save 2 preview frames for visual QA via read_file
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    base_slides[0].save(PREVIEW_DIR / "gif_preview_rescue.png")
    base_slides[3].save(PREVIEW_DIR / "gif_preview_failure.png")

    # Build smooth looping sequence (hold 2.8s per slide + 3-step 0.24s crossfade)
    frames: list[Image.Image] = []
    durations_ms: list[int] = []
    for i in range(len(base_slides)):
        cur = base_slides[i]
        nxt = base_slides[(i + 1) % len(base_slides)]
        frames.append(cur)
        durations_ms.append(2800)
        for alpha in (0.33, 0.67):
            blended = Image.blend(cur, nxt, alpha)
            frames.append(blended)
            durations_ms.append(120)

    # Shared global adaptive 256-color palette for compact, crisp GIF strictly < 1.8 MB
    pal_frames = [f.quantize(colors=220, method=Image.Quantize.MEDIANCUT) for f in frames]
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    pal_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )
    sz = OUT_GIF.stat().st_size
    print(f"Saved {OUT_GIF} ({W}x{H}, {len(pal_frames)} frames, {sz/1024:.1f} KiB)")
    assert sz < 1_800_000, f"Hero GIF exceeded 1.8 MB: {sz} bytes"


if __name__ == "__main__":
    main()
