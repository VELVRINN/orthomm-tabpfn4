# OrthoMM-TabPFN — Leak-Free Orthogonal Multimodal Compression & Smart Modality Routing for TabPFN-4

> **Prior Labs Advent of TabPFN-4 · Door 24: Multimodal TabPFN ("Holly's Sorting Room")**
>
> *Built with PriorLabs-TabPFN · Zero-Key Offline Reproduction · 57 Datasets · 388 Audited Hosted TabPFN-4 Calls*

<p align="center">
  <a href="https://youtu.be/NrQO1YdOuw0">
    <img src="assets/thumbnail_door24.png" alt="Watch OrthoMM-TabPFN Door 24 Walkthrough Video on YouTube" width="960" />
  </a>
</p>

- **Walkthrough Video (YouTube):** https://youtu.be/NrQO1YdOuw0
- **Public Repository:** https://github.com/VELVRINN/orthomm-tabpfn4

<p align="center">
  <img src="assets/clips/holly_what_tabpfn_sees.gif" alt="Holly's Sorting Room — What TabPFN-4 Actually Sees (3 Rescues + 1 Honest Failure)" width="960" />
</p>

---

## Direct Answer to Door 24: How Should Holly Combine Images, Text, and Tabular Data for TabPFN-4?

Feeding raw 768-dimensional vision or text embeddings directly into TabPFN-4 breaks its tabular in-context attention in **four mathematically distinct ways**: (1) **simplex collapse** under TabPFN's per-column standardization of PCA projections, (2) **in-sample target leakage** when supervised probes or ridge heads are fit without nested out-of-fold (OOF) calibration, (3) **tabular redundancy** where multimodal probes duplicate existing structured columns instead of extracting orthogonal residual signal, and (4) **attention dilution** when fixed 30-PCA embeddings crowd out tabular features and bloat API upload volume.

**OrthoMM-TabPFN** solves all four with a drop-in, zero-leakage compression and gating pipeline (`orthomm/`) paired with an empirical **Smart Modality Routing Law** discovered across **57 benchmarks** (`MulTaBench Core-40 × 3 folds`, `STRABLE-12`, and `5` Raw-Image Dual-Vision + `Qwen3-VL-4B` datasets):

| Modality Regime | Recommended Production Route | Verified Evidence |
|---|---|---|
| **Images & Image-Text Tables** (Hosted `TabPFN-4` or Local `TabPFN-3.5`) | **`OrthoMM L5-Dual`** (`DINOv2-reg-base` + `SigLIP-base-224` + Cross-Modal `z_align` + FWL + Procrustes PLS + LOO k-NN + RoFE) | **`40W / 0T / 0L`** vs. Drop-MM on Core-40 × 3 folds (`p < 1e-11`); **`5 / 5` (`100%`)** wins over BOTH `L3a 30-PCA` and `L5 Base` on Hosted `TabPFN-4` raw-image benchmarks (`-43.4%` uploaded cells) |
| **Hosted Text-Only & Short-String / Code Tables** (`TabPFN-4` Cloud API) | **`TabPFN-4-Plus` Native Text** (`text_handling="advanced"`, **skip** external BGE/E5) | Beats external LMs **`19W / 1L`** on `Text-20` (`Elo 2563.4 vs 2052.5`, `p_holm = 0.00027`) & **`11W / 1L`** on `STRABLE-12` (`Elo 2575.3 vs 1928.2`, `p = 0.0049`); adding BGE to short codes **hurts `0W / 6L`** (`p = 0.031`) |
| **Local `TabPFN-3.5` or Strict Flat `12k`-Credit Cap** | **`OrthoMM L5`** (`k <= 32` adaptive width) | **`40W / 0L`** vs. `L0` (`+25.97%` med error cut), **`23W / 17L`** vs. `30-PCA` using **`-69.3%` fewer multimodal cols** (`11.3` vs. `36.8`), **`25W / 4L`** vs. `skrub`, flat `12,000` hosted credits/split (vs. `med 16.9k / max 40.3k` native text surcharge) |
| **High-Value Semantic Imagery** (e.g., couture pricing, bouquet styling) | **Optional `L6` (`+Qwen3-VL-4B` Zero-Shot Attributes)** | Improves Hosted `TabPFN-4` on **`2 / 3`** (`Khaadi 1502.1 → 1459.8` PKR, `Flower 1.3816 → 1.3789` LL) and ties `1 / 3` (`Mango` mass geometry `0.0387`), at `598–884s` T4 extraction cost |

---

## Architecture Blueprint (`orthomm/`)

![OrthoMM-TabPFN Architecture Blueprint](assets/figures/fig6_orthomm_architecture_blueprint.png)

Every module in `orthomm/` (`rofe.py`, `supervised.py`, `neighborhood.py`, `budget_gate.py`, `pipeline.py`, `forensics.py`) is **100% leak-free, pure NumPy/SciPy/scikit-learn**, handles binary, multiclass (verified up to `C = 114` classes on Spotify), and regression with optional `groups_tr`, and guarantees exact **`N_test = 1` batch invariance** (`max_abs_diff = 0.0`).

---

## Proof 1: Four Controlled Mathematical Proofs (`0` API Tokens)

Before touching real benchmarks, `src/verify_math_proofs.py` isolates each failure mode under controlled synthetic data (`results/eval/phase0_math_proofs.json`):

![4 Controlled Mathematical Proofs](assets/figures/fig1_math_proofs_four_pillars.png)

| Failure Mode Isolated | Naive Baseline Failure | OrthoMM Fix | Verified Metric Delta |
|---|---|---|---|
| **1. Whitening Simplex Collapse** (`N=60, d=768, k=59`) | Unrotated PCA after TabPFN col-std collapses all pairwise distances to a regular simplex (`r = 0.00000`, `CV = 0.0`) | **`R2 + RoFE-PCA`** (train mean-bias removal + Haar `R ∈ O(k)`) | Pairwise distance correlation **`0.00000 → 0.97146`** |
| **2. In-Sample Target Leakage & Scale Mismatch** (`d=768`, pure noise, 5 seeds) | In-sample `RidgeCV` (`|r| = 0.9560`) & unnested `LightTAR` (`|r| = 0.8993`) hallucinate signal on pure noise (`N=200`) | **Nested `K=5` OOF + training-derived $\kappa$ variance matching** | Spurious `|r|`: **`0.9560 → 0.0818`** (`N=200`), **`0.7622 → 0.0462`** (`N=1000`); $\kappa$ `std_ratio = 1.002`; **`N_test=1` diff = `0.0`** |
| **3. Tabular Redundancy** (`N=800, p_tab=10, d=768`) | Direct OOF embedding probe copies `X_tab` (`|r_tab| = 0.8853` reg / `0.8648` bin) and misses unique MM signal (`0.4465`) | **Frisch-Waugh-Lovell (FWL) Double-Residualization** + Procrustes PLS | Tab redundancy **`0.8853 → 0.0046`** (reg), **`0.8648 → 0.0017`** (bin); unique MM signal **`0.4465 → 0.9928`** |
| **4. Nonlinear Manifold & Entity Leakage** (`384-d` antipodal XOR + duplicate entities) | Linear `LogRegCV` fails XOR (`0.5668` AUC); unmasked k-NN leaks entity IDs (`1.0000` spurious AUC) | **Group-Masked LOO Cosine k-NN** | XOR Test AUC **`0.5668 → 1.0000`**; duplicate-entity leak suppressed **`1.0000 → 0.4430`** (chance) |

---

## Proof 2: 7-Rung Cumulative Ablation on Local `TabPFN-3.5-Fast` (`40 × 3 = 120` Splits, `0` API Tokens)

On Colab L4 (`results/eval/phase1_tabpfn35_ablation.json`), we isolate every single architectural component across all 40 `MulTaBench Core` datasets × 3 folds (**Friedman $\chi^2 = 135.52$, $p = 1.60 \times 10^{-27}$**):

![7-Rung Cumulative Ablation on TabPFN-3.5-Fast](assets/figures/fig2_tabpfn35_7rung_ablation.png)

| Rung | Description | Mean MM Cols | Mean Norm Score (`0..1`) | Median Rel. Error Cut vs `L0` | Key Pairwise Contrast (Holm-Adjusted) |
|---|---|---:|---:|---:|---|
| **`L0`** | Drop Multimodal (Tabular Only) | `0.0` | `0.0000` | `+0.00%` | Baseline (`0/40` wins) |
| **`L3b`** | `R2 + RoFE-PCA` only (adaptive width) | `11.3` | `0.6570` | `+16.49%` | `40W/0L` vs `L0` (`p_holm < 1e-6`) |
| **`L4`** | `+ Nested OOF + Procrustes LightTAR PLS` | `11.3` | `0.8932` | `+24.10%` | **`36W/4L` vs `L3b`** (`p_holm < 1e-6`) |
| **`L3a`** | Naive Unrotated `30-PCA` per modality | `36.8` | `0.8960` | `+25.53%` | Strong naive ceiling, `3.25×` wider |
| **`L4_full`** | `+ FWL Double-Resid + LOO k-NN + Surface` (ungated) | `11.3` | `0.9286` | `+25.97%` | **`27W/13L` vs `L4`** (`p_raw = 0.045`) |
| **`L5`** | **Full Adaptive `OrthoMM` (+ Nadeau-Bengio Gate)** | **`11.3` (`-69.3%`)** | **`0.9219`** | **`+25.97%`** | **`40W/0L` vs `L0`**, **`23W/17L` vs `L3a`**, **`25W/4L` vs `L2 skrub`** (29 text sets) |

*Stage-3 Gate Telemetry:* `119 / 120` folds accepted (`1/120` conservative rejection on `MUL_IMAGE_FLOWER_BOUQUETS f0`); **`0 / 40` datasets suffered negative transfer** under `L5`.

---

## Proof 3: Hosted `TabPFN-4` Full-Benchmark Sweep (`40 × 3 = 120` Paired Splits)

Across all **40 `MulTaBench Core` datasets × 3 folds = 120 paired splits** on hosted `TabPFN-4` (`v4_default`, `n_estimators=4`, `results/eval/phase1_tabpfn4_master.json`, verified up to `114` classes on Spotify):

![Hosted TabPFN-4 Full-Benchmark Core-40 Sweep](assets/figures/fig3_tabpfn4_core40_master.png)

| Scope (`TabPFN-4` 3-Fold Paired Lock) | `L5` vs `L0` Win/Tie/Loss | Median Rel. Error Cut | Mean Rel. Error Cut | Wilcoxon $p$-value |
|---|---:|---:|---:|---:|
| **All Core-40 (`40 × 3 = 120` splits)** | **`40W / 0T / 0L` (`100%`)** | **`+25.88%`** | **`+29.25%`** | **`< 1e-11`** |
| **Image Only (`11` datasets)** | **`11W / 0T / 0L` (`100%`)** | **`+30.90%`** | `+29.71%` | `0.000977` |
| **Text Only (`20` datasets)** | **`20W / 0T / 0L` (`100%`)** | **`+25.58%`** | `+32.96%` | `2.0e-06` |
| **Image + Text (`9` datasets)** | **`9W / 0T / 0L` (`100%`)** | **`+20.17%`** | `+20.44%` | `0.003906` |

- **API Upload Cell Efficiency (Fold 0):** `OrthoMM L5` uploads **`13.18M` cells vs. `23.27M` for `L3a Naive 30-PCA`** (**`-43.38%` fewer uploaded cells**) while remaining statistically tied on MulTaBench's cached base embeddings (`18W / 22L`, `p_holm = 0.179`, Elo `1660` vs. `1706`) — and flipping to **`5 / 5` decisive wins over `L3a`** once upgraded to Dual Open Vision below!

---

## Proof 4: The Unpublished `TabPFN-4-Plus` Native Text Routing Law (`Text-20` + `STRABLE-12`)

We ran an honest head-to-head audit of hosted `TabPFN-4`'s native `text_handling="advanced"` (`L1 Native`) against external `e5`/`bge` embeddings (`L5`), `skrub TableVectorizer` (`L2`), and hybrid `L5 + Native` across `MulTaBench Text-20` (`20` datasets) and `STRABLE-12` (`6` Short-String/Code tables + `6` Free-Text tables):

![Unpublished TabPFN-4-Plus Native Text Routing Law](assets/figures/fig4_native_text_routing_law.png)

| Text Benchmark | `L0` Drop-Text Elo | `L2` skrub Elo | `L5` OrthoMM (Ext. LM) Elo | `L5 + Native` Hybrid Elo | **`L1` TabPFN-4 Native Elo** | Key Statistical Finding |
|---|---:|---:|---:|---:|---:|---|
| **`MulTaBench Text-20` (`N=20`)** | `1000` | — | `2052.5` | `2504.9` | **`2563.4`** | `L1 vs L5 = 19W/1L` (`p_holm=0.00027`); `L5+Nat vs L1 = 9W/11L` (tie, `p=0.43`) |
| **`STRABLE Short Codes` (`N=6`)** | `1000` | `1914.6` | `1837.2` | `2027.3` | **`2422.4`** | **Adding BGE to short codes HURTS Native `0W/6L` (`p = 0.031`)!** |
| **`STRABLE Free Text` (`N=6`)** | `1000` | `1858.5` | `1809.8` | `2264.4` | **`2565.9`** | `L1 vs L5 = 6W/0L` (`p = 0.031`); `L1` beats `L5+Native` `5W/1L` (`p = 0.0625`) |
| **Empirical Credit Cost / Split** | `12.0k` | `12.0k` | **`12.0k` (flat)** | `med 16.9k / max 40.3k` | `med 16.9k / max 40.3k` | Native text bills **`+20–150%` surcharge** (`+337k` across 64 native calls) |

---

## Proof 5: Dual Open Vision (`DINOv2 + SigLIP + z_align`) & `Qwen3-VL-4B` (`L6`) Across 5 Raw-Image Benchmarks

When we extract fresh raw-image embeddings using complementary open encoders (**`DINOv2-with-registers-base`** for geometry/texture + **`SigLIP-base-patch16-224`** for semantics/OCR + cross-modal `z_align`) and evaluate on **both** local `TabPFN-3.5-Fast` and hosted `TabPFN-4`:

![Dual-Vision Complementarity and Qwen3-VL-4B L6](assets/figures/fig5_dual_vision_and_vlm_l6.png)

### Hosted `TabPFN-4` Raw-Image Results (Phase 1.5 — Lower Error Is Better)

| Raw-Image Dataset (`Metric`) | `L0` Drop-MM | `L3a` Naive 30-PCA (`dino-s`) | `L5 Base` (`dino-s`) | **`L5-Dual` (`DINOv2+SigLIP`)** | **`L6` (`+Qwen3-VL-4B`)** | Winner vs `L3a` |
|---|---:|---:|---:|---:|---:|---|
| **`Khaadi Clothes`** (`RMSE`, PKR) | `4395.6` | `1568.7` | `2085.7` | **`1502.1`** | **`1459.8`** | **`L6` (`-6.9%` vs `L3a`, `-66.8%` vs `L0`)** |
| **`Mango Mass`** (`RMSE`, kg) | `0.0781` | `0.0555` | `0.0444` | **`0.0387`** | `0.0387` | **`L5-Dual` (`-30.3%` vs `L3a`, `-50.5%` vs `L0`)** |
| **`Flower Bouquets`** (`LogLoss`) | `1.5559` | `1.4054` | `1.5559` *(gate)* | **`1.3816`** | **`1.3789`** | **`L6` (`-265 bps` vs `L3a`)** |
| **`Amazon Bestseller`** (`RMSE`, log-rank) | `0.9683` | `0.6186` | `0.6453` | **`0.5451`** | — | **`L5-Dual` (`-11.9%` vs `L3a`)** |
| **`PetFinder 14.6k`** (`LogLoss`) | `1.5992` | `1.2645` | `1.2805` | **`1.2111`** | — | **`L5-Dual` (`-534 bps` vs `L3a`)** |

**Headline:** On hosted `TabPFN-4`, **`OrthoMM L5-Dual` beats BOTH `L3a Naive 30-PCA` AND `L5 Base` on `5 / 5` (`100%`) raw-image benchmarks**, and zero-shot `Qwen3-VL-4B` (`L6`) adds genuine lift on `2 / 3` (`Khaadi +42.2 PKR`, `Flower -0.0027 LL`) while tying geometric `Mango` mass (`0.0387`). On `TabPFN-3.5-Fast`, `L5-Dual` beats both single encoders `4 / 5` times (`DINOv2` leads geometric Mango `0.0434 vs 0.0462`; `SigLIP` leads OCR/semantic Amazon `0.5393 vs 0.6474`; `Dual` fuses both).

---

## Proof 6: 4-Layer Visual Forensics — 2 Top Rescues & 2 Honest Failures

Each held-out card (`assets/forensics/card_01..card_10.png`) audits **(1) Prediction Flip**, **(2) DINOv2 Probe Patch Saliency + Exact Modality Attribution**, **(3) Nearest-Neighbor Shift (`L0 → L5`)**, and **(4) Causal Text Occlusion**:

| Top Rescue #1 — Khaadi Couture (`#50`, `L0 5,516 → L5 27,464` vs True `29,990` PKR) | Top Rescue #2 — PetFinder (`#967`, `p(y) 0.00 → 0.43`, Neighbors `c=0,0,0 → c=7,7,7`) |
|---|---|
| ![Khaadi Couture Rescue](assets/forensics/card_05_rescue_reg_image_khaadi_clothes_r50.png) | ![PetFinder Rescue](assets/forensics/card_01_rescue_mul_image_petfinder_r967.png) |

| Honest Failure #1 — Amazon Bestseller (`#205`, `L0 3.1 → L5 1.7` vs True `3.6`) | Honest Failure #2 — PetFinder (`#4571`, `p(y) 0.17 → 0.00`, misleading breed text) |
|---|---|
| ![Amazon Honest Failure](assets/forensics/card_10_failure_reg_image_amazon_best_seller_r205.png) | ![PetFinder Honest Failure](assets/forensics/card_02_failure_mul_image_petfinder_r4571.png) |

All 10 held-out forensic cards (`6` Rescues + `4` Honest Failures) are interactively explorable in **Holly's Sorting Room** (`make dashboard`).

---

## Audited Hosted TabPFN-4 Token Ledger (`results/eval/token_ledger.jsonl`)

Every single hosted API call was preflight-quoted via `estimate_cost(..., model_version="v4", n_estimators=4)` and audited against live `get_api_usage()` deltas:

| Metric | Audited Value |
|---|---|
| Total Cached Hosted `TabPFN-4` Calls | **`388`** (`387` paid calls + `1` zero-token prior fallback on `STRABLE/medicines L0`) |
| Cumulative Door 24 Actual Tokens Spent | **`4,977,110`** (strictly inside `5,050,000` hard breaker) |
| Phase 0 / Phase 2 / Dashboard Reproduction Tokens | **`0`** |
| Native Text Billing Surcharge (`L1` & `L5+Native`, 64 calls) | `med 16,900` / `max 40,300` tokens/split (`+337,110` above `12k` flat numeric floor) |

---

## Honest Reporting: Where `OrthoMM` Did Not Help (and Why)

1. **Hosted Text-Only Tables & Short Codes:** On hosted `TabPFN-4`, native `text_handling="advanced"` (`L1`) decisively beats external `e5`/`bge` embeddings (`19W/1L` on `Text-20`, `11W/1L` on `STRABLE-12`). Worse, concatenating external BGE features onto short codes/identifiers **degrades native `TabPFN-4` `0W / 6L` (`p = 0.031`)**. Our Routing Law explicitly advises skipping external text embeddings on hosted text-only tables unless a strict flat `12k` credit budget applies.
2. **Base Single-Vision Embeddings (`dino-small`) vs. `L3a` on Hosted `TabPFN-4`:** When constrained to MulTaBench's older cached `dino-small` (`384d`), `L5` ties `L3a 30-PCA` statistically (`18W/22L, p_holm=0.179`) while saving `-43.4%` uploaded cells. Replacing `dino-small` with Dual Open Vision (`DINOv2-reg + SigLIP-224`) is what unlocks the decisive `5 / 5` win over `L3a` on hosted `TabPFN-4`.
3. **Zero-Shot VLM (`L6 Qwen3-VL-4B`) Latency vs. Gain:** Extracting 3 structured VLM attributes took `598–884s` on T4 per 400–600-row table and improved semantic pricing/style (`Khaadi`, `Flower`) while providing zero gain on continuous physical geometry (`Mango` mass).
4. **Honest Failure Cases:** 4 of our 10 forensic cards (`card_02`, `card_04`, `card_06`, `card_10`) document real held-out rows where multimodal embeddings over-corrected tabular priors (e.g., misleading listing text or unrepresentative product thumbnails).

---

## One-Command Zero-Key Reproduction

Fresh clones require **zero API keys, zero GPUs, and zero raw dataset downloads** to verify every math proof, inspect all 6 figures, and launch **Holly's Sorting Room**:

```bash
git clone https://github.com/VELVRINN/orthomm-tabpfn4.git && cd orthomm-tabpfn4
pip install -r requirements.txt
OMP_NUM_THREADS=1 make verify      # Runs secret audit, py_compile, math/phase1/phase2 tests & headless Streamlit AppTest
OMP_NUM_THREADS=1 make dashboard   # Launches Holly's Sorting Room (4-tab interactive dashboard on localhost:8501)
OMP_NUM_THREADS=1 make figures     # Regenerates all 10 forensic cards, hero GIF, and 6 publication figures from cached JSONs
```

---

## Citations & Acknowledgments

- **Built with PriorLabs-TabPFN** (`TabPFN-4`, `TabPFN-3.5-Fast`, `tabpfn-client`).
- **MulTaBench** (`multabench` Core-40 multimodal tabular benchmark suite).
- **STRABLE** (`strable` string-rich tabular benchmark suite) & **skrub** (`TableVectorizer`).
- **Open Encoders:** Meta `facebook/dinov2-with-registers-base`, Google `google/siglip-base-patch16-224`, BAAI `BAAI/bge-small-en-v1.5`, Alibaba `Qwen/Qwen3-VL-4B-Instruct` (Apache-2.0).
- **Statistical Foundations:** Frisch-Waugh-Lovell (1933), Nadeau & Bengio (2003) resampled CV variance correction, Bradley-Terry pairwise Elo, Holm-Bonferroni FWER control.
