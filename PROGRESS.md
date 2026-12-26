# PROGRESS.md — Advent of TabPFN-4 Door 24 (`OrthoMM-TabPFN`)

## Goal
Build **OrthoMM-TabPFN**: a universal, leak-free orthogonal multimodal compression and adaptive budget-gating pipeline (`R2 + RoFE-PCA`, Nested OOF + FWL Double-Residualization + Procrustes-Aligned LightTAR Reg-PLS with $\kappa$ variance matching, Group-Masked LOO Cosine k-NN, Cross-Modal Alignment, Adaptive Column Budget Law, and Nadeau-Bengio Lift Gate) benchmarked across `MulTaBench Core-40`, `STRABLE-12`, and `5` Raw-Image Forensic datasets for TabPFN-4.

## Constraints
- **Zero Heavy Local Compute (MacBook M2 8 GB RAM):** MacBook is strictly for code editing, lightweight metadata/unit tests (`OMP_NUM_THREADS=1`), and zero-cost `estimate_cost()` preflight. ALL heavy embedding extraction, local `TabPFN-3.5`, and VLM runs execute on cloud GPUs.
- **Hard Cumulative Token Circuit Breaker (`<= 5,050,000` tokens across Phase 1 + 1.5):** Phase 0 and Phase 2 spend strictly `0` paid TabPFN-4 API tokens.
- **License & Git Hygiene:** Strictly gitignore `.env`, `data/raw/`, `data/hf_cache/`, `data/multabench_cache/`, `data/strable_cache/`, `results/cache/`, `exports/*.mp4`, `exports/*.wav`, `exports/audio_*`, `exports/render_tmp*`. Never track raw benchmark archives or third-party image zips.
- **Isolation:** Keep Door 08, Door 10, Door 15, Door 17, Door 22, and `prior labs` workspaces completely untouched.
- **Stop Rule:** Stop cleanly after Phase 2 verification before Phase 3 walkthrough video rendering, thumbnail creation, and `git init` / `git push`.

## Done
- **Phase 0 (Verified, `0` API tokens):** Built workspace scaffold, `.venv`, 7-module `orthomm/` library, verified all 4 synthetic math proofs (`phase0_math_proofs.json`), audited `MulTaBench Core-40`, `STRABLE-12`, and `5` Raw-Image datasets, and logged `184` zero-cost `TabPFN-4` preflight quotes (`phase0_token_preflight.json`).
- **Phase 1 + Phase 1.5 (Verified, `4,977,110 / 5,050,000` cumulative tokens across `388` cached calls):**
  - **Stage 1A (`TabPFN-3.5-Fast`, Colab L4, `0` API tokens):** `40 × 3 = 120` splits, Friedman $\chi^2 = 135.52$ ($p = 1.60\times 10^{-27}$), `L5` achieves `40W/0L` vs `L0` (`+25.97%` med rel error cut), `23W/17L` vs `L3a` at `-69.3%` fewer multimodal columns (`11.3` vs `36.8`), `25W/4L` vs `L2 skrub`, `119/120` gate accepts, `0/40` negative transfer.
  - **Stage 1B (Colab T4, `0` API tokens):** Dual Open Vision (`DINOv2-reg-base` + `SigLIP-224` + `z_align`) beats single encoders `4/5` on `TabPFN-3.5-Fast`; zero-shot `Qwen3-VL-4B` (`L6`) rescues `Khaadi` (`-1368.0 → -1335.0`); generated 10 held-out 4-layer forensic cards.
  - **Stage 1C + Phase 1.5 (Hosted `TabPFN-4`, `388` cached calls, `4,977,110` tokens, `usage = 32,854,135 / 50,000,000`):**
    - Exact symmetric **`120 / 120` (`40 × 3` folds)** Core-40 Lock: **`40W / 0T / 0L`** (`+25.88%` median / `+29.25%` mean rel error reduction, `p < 1e-11`); Image `11/11 (+30.90%)`, Text `20/20 (+25.58%)`, Image-Text `9/9 (+20.17%)`; `-43.38%` uploaded cells vs `L3a` (`13.18M vs 23.27M`).
    - Unpublished **`TabPFN-4-Plus` Native Text Routing Law:** `L1 Native` beats external LMs `19W/1L` on `Text-20` (`Elo 2563.4 vs 2052.5`, `p_holm=0.00027`) and `11W/1L` on `STRABLE-12` (`Elo 2575.3 vs 1928.2`, `p=0.0049`); adding BGE to short codes hurts `0W/6L` (`p=0.031`); native text carries `+20–150%` credit surcharge (`med 16.9k / max 40.3k` vs flat `12k`).
    - **Priority-5 Raw-Image Hosted `TabPFN-4` Breakthrough:** **`L5-Dual` beats BOTH `L3a 30-PCA` AND `L5 Base` on `5 / 5` (`100%`)** raw-image benchmarks (`Khaadi 1502.1 vs 1568.7`, `Mango 0.0387 vs 0.0555`, `Flower 1.3816 vs 1.4054`, `Amazon 0.5451 vs 0.6186`, `PetFinder 1.2111 vs 1.2645`), and **`L6 Qwen3-VL-4B` improves `2 / 3`** (`Khaadi → 1459.8`, `Flower → 1.3789`, `Mango` tie `0.0387`).
- **Phase 2 Packaging Sprint (`0` API tokens):**
  - Polished all 10 forensic cards (`assets/forensics/card_01..card_10.png`, `67.4–112.4 KB` each, trimmed bleed, clean text wrapping) and generated hero looping GIF (`assets/clips/holly_what_tabpfn_sees.gif`, `960×420`, `1.20 MiB < 1.8 MB`).
  - Generated and visually verified all 6 300-DPI dark-slate publication figures (`assets/figures/fig1..fig6.png`, zero overlaps or clipped text).
  - Built 4-tab dark-mode Streamlit dashboard (`app/holly_sorting_room.py` + `.streamlit/config.toml`) with zero `tabpfn_client` / `data/` cache dependencies.
  - Wrote judge-ready `README.md`, minimal Streamlit-Cloud `requirements.txt`, updated `Makefile` (`audit-secrets`, `figures`, `verify`, `dashboard`), and `tests/test_phase2_app.py`.

- **Phase 3 (Verified, `0` TabPFN API tokens, `0` active Colab sessions):**
  - Wrote 7-beat documentary script (`src/video_script.py` -> `docs/video_script.md`, `428` words, `13` chunks) and synthesized speaker `Ryan` via one brief Colab T4 `Qwen3-TTS-12Hz-1.7B-CustomVoice` pass (`door24-tts`, auto-terminated cleanly).
  - Rendered `exports/orthomm_tabpfn_door24.mp4` (`1920×1080`, `30 fps`, H.264 High `crf 17`, `yuv420p`, `+faststart`, `48 kHz` stereo AAC `192k`, `235.97s` = `3:56`, `76.74 MB`, `tempo = 1.06×`, **`av_sync_delta_s = 0.0000s`**, **`-14.5 LUFS`**, **True Peak `-1.5 dBFS`**, smooth tail RMS `-14.95 → -25.86 → -45.16 dB`), visually verified all 48 contact-sheet frames and 6 full-res QA frames via `read_file`.
  - Built & visually verified matching `1280×720` YouTube thumbnail (`assets/thumbnail_door24.png`, `615.5 KiB < 2 MB`, clean Khaadi #50 photo + DINOv2 saliency crops, mobile-legible at `320×180`, clear bottom-right timestamp safe zone) and added thumbnail validation to `tests/test_phase2_app.py`.
  - Staged clean local git repo on `main` (NO remote / NO push yet) and verified a zero-key fresh clone in `/tmp/orthomm_clone_test` passes `OMP_NUM_THREADS=1 make verify`.

## In progress
- Phase 3 complete and locally committed on `main` — paused cleanly before adding a GitHub remote or running `git push`.

## Decisions
- Use deterministic pure NumPy/SciPy/scikit-learn implementations in `orthomm/` with exact `N_test=1` batch invariance.
- Keep all Phase 2 dashboard views strictly backed by cached `results/eval/` JSON/JSONL and tracked PNGs so fresh clones reproduce everything with 0 API keys and 0 GPUs.

## Known bugs / Blockers
- None.

## Next step
- Wait for user to upload `exports/orthomm_tabpfn_door24.mp4` + `assets/thumbnail_door24.png` to YouTube and provide the live YouTube URL + target GitHub repo URL to embed and push `main`.
