"""Studio YouTube Thumbnail Generator for Door 24 (OrthoMM-TabPFN).

Renders a crisp 1280x720 PNG at `assets/thumbnail_door24.png` (< 2 MB) using headless Playwright
Chromium, matching our dark-slate Advent series aesthetic (#0B1220 -> #111C33, emerald/cyan/amber),
embedding the real held-out Khaadi Couture #50 photo + DINOv2 embroidery saliency overlay
cropped cleanly from tracked `assets/forensics/card_05_rescue_reg_image_khaadi_clothes_r50.png`,
and keeping the bottom-right 160x60 px safe zone completely clear for YouTube's duration timestamp.

Usage:
  /usr/local/bin/python3 src/make_thumbnail.py [--preview]
"""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
KHAADI_CARD = ROOT / "assets" / "forensics" / "card_05_rescue_reg_image_khaadi_clothes_r50.png"
OUT_PNG = ROOT / "assets" / "thumbnail_door24.png"
PREVIEW_320 = ROOT / "exports" / "render_tmp" / "thumb_mobile_320x180.png"


def _crop_panel_clean(card_im: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """Crop panel and trim outer dark border frame cleanly."""
    sub = card_im.crop(box).convert("RGB")
    arr = np.asarray(sub, dtype=np.int16)
    # Trim border pixels that match background (#0B1220) or panel (#111C33) or emerald/cyan frame
    bg1 = np.array([11, 18, 32], dtype=np.int16)
    bg2 = np.array([17, 28, 51], dtype=np.int16)
    d1 = np.abs(arr - bg1).max(axis=2)
    d2 = np.abs(arr - bg2).max(axis=2)
    mask = (d1 > 18) & (d2 > 18)
    ys, xs = np.where(mask)
    if len(xs) > 10 and len(ys) > 10:
        x0, x1 = int(xs.min()) + 3, int(xs.max()) - 3
        y0, y1 = int(ys.min()) + 3, int(ys.max()) - 3
        if x1 - x0 > 60 and y1 - y0 > 60:
            sub = sub.crop((x0, y0, x1, y1))
    return sub


def _to_data_uri(im: Image.Image, size: tuple[int, int] = (232, 232)) -> str:
    im_r = im.resize(size, resample=Image.Resampling.LANCZOS)
    buf = BytesIO()
    im_r.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_thumbnail(make_mobile_preview: bool = False) -> Path:
    from playwright.sync_api import sync_playwright

    with Image.open(KHAADI_CARD) as card_im:
        w, h = card_im.size
        # Polished card is 1232x506: ax1=[0.025..0.260, 0.11..0.76], ax2=[0.280..0.515, 0.11..0.76]
        # Start below the matplotlib axes titles (y >= 0.265*h) and strictly inside the 2px spines
        photo_box = (int(0.029 * w), int(0.268 * h), int(0.256 * w), int(0.878 * h))
        sal_box = (int(0.284 * w), int(0.268 * h), int(0.511 * w), int(0.878 * h))
        photo_im = _crop_panel_clean(card_im, photo_box)
        sal_im = _crop_panel_clean(card_im, sal_box)

    photo_uri = _to_data_uri(photo_im, size=(236, 236))
    sal_uri = _to_data_uri(sal_im, size=(236, 236))

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1280px; height: 720px; overflow: hidden;
    background: radial-gradient(circle at 20% 22%, #152544 0%, #0B1220 58%, #070C17 100%);
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Inter', 'Helvetica Neue', sans-serif;
    color: #F8FAFC;
    position: relative;
  }}
  .grid-bg {{
    position: absolute; inset: 0;
    background-image:
      linear-gradient(rgba(56,189,248,0.045) 1px, transparent 1px),
      linear-gradient(90deg, rgba(16,185,129,0.045) 1px, transparent 1px);
    background-size: 48px 48px;
  }}
  .glow-l {{
    position: absolute; left: -120px; top: -80px; width: 520px; height: 520px; border-radius: 50%;
    background: radial-gradient(circle, rgba(16,185,129,0.20) 0%, rgba(16,185,129,0) 70%);
  }}
  .glow-r {{
    position: absolute; right: -80px; top: -60px; width: 520px; height: 520px; border-radius: 50%;
    background: radial-gradient(circle, rgba(56,189,248,0.20) 0%, rgba(56,189,248,0) 70%);
  }}
  .wrap {{
    position: relative; z-index: 2;
    display: flex; width: 100%; height: 100%;
    padding: 40px 44px 72px 52px;
    gap: 30px;
    align-items: center;
  }}
  .left {{
    width: 51%;
    display: flex; flex-direction: column; justify-content: center;
  }}
  .top-pill {{
    display: inline-flex; align-items: center; gap: 10px;
    align-self: flex-start;
    padding: 8px 18px; border-radius: 999px;
    background: rgba(16,185,129,0.14);
    border: 1.5px solid rgba(16,185,129,0.58);
    color: #34D399;
    font-size: 16px; font-weight: 800; letter-spacing: 1.8px;
  }}
  .dot {{
    width: 9px; height: 9px; border-radius: 50%; background: #10B981;
    box-shadow: 0 0 10px #10B981;
  }}
  .headline {{
    margin-top: 20px;
    font-size: 92px; font-weight: 900; line-height: 0.94; letter-spacing: -3.0px;
    text-shadow: 0 10px 34px rgba(0,0,0,0.65);
  }}
  .h-top {{ color: #F8FAFC; display: block; }}
  .h-bot {{
    display: block; margin-top: 8px;
    background: linear-gradient(92deg, #10B981 0%, #38BDF8 58%, #F59E0B 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .sub-pill {{
    margin-top: 26px; align-self: flex-start;
    padding: 10px 18px; border-radius: 10px;
    background: rgba(15,23,42,0.92);
    border: 1.5px solid rgba(56,189,248,0.48);
    color: #E2E8F0;
    font-size: 16px; font-weight: 800; letter-spacing: 1.0px;
  }}
  .sub-line {{
    margin-top: 16px;
    font-size: 21px; font-weight: 600; color: #94A3B8; letter-spacing: 0.2px;
  }}
  .right {{
    width: 49%;
    display: flex; flex-direction: column; justify-content: center;
    padding-bottom: 10px;
  }}
  .glass-card {{
    background: linear-gradient(160deg, rgba(17,28,51,0.94) 0%, rgba(11,18,32,0.96) 100%);
    border: 2px solid rgba(56,189,248,0.34);
    border-radius: 22px;
    padding: 20px 22px 20px 22px;
    box-shadow: 0 28px 70px rgba(0,0,0,0.65);
  }}
  .card-hdr {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 14px;
  }}
  .card-title {{
    font-size: 15px; font-weight: 800; letter-spacing: 1.2px;
    color: #34D399; text-transform: uppercase;
  }}
  .rescue-pill {{
    padding: 5px 12px; border-radius: 999px;
    background: rgba(16,185,129,0.18);
    border: 1.5px solid #10B981;
    color: #6EE7B7; font-size: 15px; font-weight: 800;
  }}
  .img-pair {{
    display: flex; gap: 16px; justify-content: center;
  }}
  .img-box {{
    flex: 1; display: flex; flex-direction: column; align-items: center;
    background: #070C17; border-radius: 14px; padding: 8px;
    border: 1.5px solid #243452;
  }}
  .img-box.sal {{
    border-color: rgba(56,189,248,0.72);
    box-shadow: 0 0 26px rgba(56,189,248,0.22);
  }}
  .img-box img {{
    width: 230px; height: 230px; object-fit: cover; border-radius: 10px; display: block;
  }}
  .img-cap {{
    margin-top: 7px; font-size: 13.5px; font-weight: 700; color: #CBD5E1; letter-spacing: 0.4px;
  }}
  .img-box.sal .img-cap {{ color: #38BDF8; }}
  .stats-row {{
    margin-top: 16px;
    display: flex; gap: 14px;
  }}
  .stat-badge {{
    flex: 1; border-radius: 14px; padding: 14px 16px;
    display: flex; flex-direction: column; justify-content: center;
  }}
  .stat-emerald {{
    background: rgba(16,185,129,0.14);
    border: 1.8px solid rgba(16,185,129,0.75);
  }}
  .stat-cyan {{
    background: rgba(56,189,248,0.13);
    border: 1.8px solid rgba(56,189,248,0.72);
  }}
  .stat-num {{
    font-size: 38px; font-weight: 900; line-height: 1.0; letter-spacing: -1.2px;
  }}
  .stat-emerald .stat-num {{ color: #34D399; }}
  .stat-cyan .stat-num {{ color: #38BDF8; }}
  .stat-lbl {{
    margin-top: 5px; font-size: 14.5px; font-weight: 700; color: #E2E8F0;
  }}
</style>
</head>
<body>
  <div class="grid-bg"></div>
  <div class="glow-l"></div>
  <div class="glow-r"></div>
  <div class="wrap">
    <div class="left">
      <div class="top-pill"><span class="dot"></span>ADVENT OF TABPFN-4 &middot; DOOR 24</div>
      <div class="headline">
        <span class="h-top">TABPFN SEES</span>
        <span class="h-bot">&amp; READS</span>
      </div>
      <div class="sub-pill">40/40 MULTABENCH &middot; STRABLE &middot; DUAL VISION</div>
      <div class="sub-line">OrthoMM &middot; Leak-Free Multimodal Compression</div>
    </div>
    <div class="right">
      <div class="glass-card">
        <div class="card-hdr">
          <div class="card-title">KHAADI #50 RESCUE</div>
          <div class="rescue-pill">5,516 &rarr; 27,464 PKR</div>
        </div>
        <div class="img-pair">
          <div class="img-box">
            <img src="{photo_uri}" />
            <div class="img-cap">Held-Out Photo</div>
          </div>
          <div class="img-box sal">
            <img src="{sal_uri}" />
            <div class="img-cap">DINOv2 Saliency</div>
          </div>
        </div>
        <div class="stats-row">
          <div class="stat-badge stat-emerald">
            <div class="stat-num">40 / 40</div>
            <div class="stat-lbl">TabPFN-4 Wins (p &lt; 1e-11)</div>
          </div>
          <div class="stat-badge stat-cyan">
            <div class="stat-num">&minus;43.4%</div>
            <div class="stat-lbl">Fewer API Cells vs PCA</div>
          </div>
        </div>
      </div>
    </div>
  </div>
</body>
</html>"""

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1)
        page.set_content(html)
        page.wait_for_timeout(150)
        page.screenshot(path=str(OUT_PNG))
        browser.close()

    sz = OUT_PNG.stat().st_size
    if sz >= 2_000_000:
        raise RuntimeError(f"Thumbnail exceeded 2 MB: {sz} bytes")

    if make_mobile_preview:
        PREVIEW_320.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(OUT_PNG) as im:
            im.resize((320, 180), resample=Image.Resampling.LANCZOS).save(PREVIEW_320)

    print(f"Rendered thumbnail -> {OUT_PNG} (1280x720, {sz/1024:.1f} KiB)", flush=True)
    return OUT_PNG


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    build_thumbnail(make_mobile_preview=args.preview)
