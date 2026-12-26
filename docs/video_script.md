# Door 24 Documentary Walkthrough Script — `OrthoMM-TabPFN` (Speaker: `Ryan`)

- **Live Walkthrough Video:** https://youtu.be/NrQO1YdOuw0
- **Public Repository:** https://github.com/VELVRINN/orthomm-tabpfn4
- **Voice:** `Qwen3-TTS-12Hz-1.7B-CustomVoice` (`Ryan`)
- **Instruct:** `Calm, warm, confident male tech explainer speaking at a steady unhurried pace with natural pauses, clear articulation, and friendly energy.`
- **Total Spoken Words:** `428` words across `13` chunks (`7` beats)
- **Estimated Runtime (~135 WPM + pauses):** `~197.2s` (`3:17`)

---

## 01 · Holly's Sorting Room

### `b1_c1` (`forensic_clip` → `exports/render_tmp/holly_forensics_1080p.mp4`)
- **Spoken:** Elf Holly's sorting room gets wish lists with photos and notes that tabular models drop. On this held-out couture listing, dropping the image makes Tab P-F-N four predict five thousand five hundred rupees on a thirty-thousand-rupee dress.
- **Caption:** `Held-out Khaadi Couture #50: Drop-MM L0 predicts 5,516 PKR on a 29,990 PKR embroidered suit.`
- **Pause After:** `0.26s`

### `b1_c2` (`forensic_clip` → `exports/render_tmp/holly_forensics_1080p.mp4`)
- **Spoken:** Ortho M-M sees the embroidery via DINO v-two saliency and reads Yarn Dyed Embroidered, landing at twenty-seven thousand four hundred sixty-four rupees—a twenty-two-thousand-rupee rescue.
- **Caption:** `OrthoMM L5 sees DINOv2 embroidery saliency + 'Yarn Dyed Embroidered' → 27,464 PKR (+21,947 rescue).`
- **Pause After:** `0.62s`

## 02 · 4 Mathematical Traps

### `b2_c1` (`figure` → `assets/figures/fig1_math_proofs_four_pillars.png`)
- **Spoken:** Why not append thirty P-C-A columns? We proved four traps in code. Tab P-F-N standardizes every column, whitening naive P-C-A into a simplex with zero distance correlation; Haar rotation, RoFE, restores zero point nine seven.
- **Caption:** `Trap 1 (Simplex Collapse): TabPFN col-std destroys naive PCA (r = 0.000); Haar RoFE restores r = 0.971.`
- **Pause After:** `0.26s`

### `b2_c2` (`figure` → `assets/figures/fig6_orthomm_architecture_blueprint.png`)
- **Spoken:** In-sample probes leak pure noise at zero point nine six—fixed by nested out-of-fold probes with kappa parity. F-W-L residualization cuts tabular redundancy to zero point zero zero five, while group-masked k-N-N solves nonlinear manifolds inside a thirty-two-column gate.
- **Caption:** `Nested OOF + κ fixes leakage (0.96→0.08); FWL isolates unique signal (0.993); LOO k-NN solves XOR (1.000).`
- **Pause After:** `0.62s`

## 03 · 7-Rung Ablation

### `b3_c1` (`figure` → `assets/figures/fig2_tabpfn35_7rung_ablation.png`)
- **Spoken:** Next, we ran a seven-rung ablation across forty MulTaBench Core datasets times three folds—one hundred twenty splits on local Tab P-F-N three-point-five fast at zero API cost.
- **Caption:** `Local TabPFN-3.5-Fast (40 Core × 3 Folds = 120 splits, 0 tokens): Friedman χ² = 135.52 (p = 1.60e-27).`
- **Pause After:** `0.26s`

### `b3_c2` (`app_clip` → `tab2_core40`)
- **Spoken:** Ortho M-M sweeps forty wins and zero losses over Drop-M-M, Friedman p one point six times ten to the minus twenty-seven—beating thirty-P-C-A twenty-three to seventeen and skrub twenty-five to four using sixty-nine percent fewer columns.
- **Caption:** `L5 beats 30-PCA (23W/17L) & skrub (25W/4L) using 69.3% fewer multimodal cols (11.3 vs. 36.8).`
- **Pause After:** `0.62s`

## 04 · 40/40 TabPFN-4 Sweep

### `b4_c1` (`figure` → `assets/figures/fig3_tabpfn4_core40_master.png`)
- **Spoken:** On hosted Tab P-F-N four across all one hundred twenty paired splits, Ortho M-M L-five sweeps forty wins, zero ties, and zero losses—cutting median error by twenty-five point nine percent.
- **Caption:** `Hosted TabPFN-4 (40 × 3 = 120 paired splits): 40W / 0T / 0L (+25.88% med err cut, p < 1e-11).`
- **Pause After:** `0.26s`

### `b4_c2` (`app_clip` → `tab2_core40`)
- **Spoken:** Every modality wins one hundred percent of datasets—images cut error thirty-one percent, text twenty-six, image-text twenty—while uploading forty-three point four percent fewer table cells than naive thirty-P-C-A.
- **Caption:** `100% win rate in every modality while cutting TabPFN-4 API upload cells −43.4% (13.18M vs 23.27M).`
- **Pause After:** `0.62s`

## 05 · Dual Vision & Qwen3-VL

### `b5_c1` (`figure` → `assets/figures/fig5_dual_vision_and_vlm_l6.png`)
- **Spoken:** On five raw-image benchmarks, DINO v-two leads mango mass and PetFinder; Sig-LIP leads Amazon and couture. Fusing both beats thirty-P-C-A and base embeddings five out of five times on Tab P-F-N four.
- **Caption:** `Hosted TabPFN-4 Raw Images: L5-Dual (DINOv2 + SigLIP + z_align) beats BOTH 30-PCA & L5-Base 5 / 5.`
- **Pause After:** `0.26s`

### `b5_c2` (`app_clip` → `tab3_routing_vision`)
- **Spoken:** Zero-shot Qwen three V-L four-B adds another forty-two rupees on Khaadi and improves Flower Bouquets log-loss, while honestly tying continuous mango mass.
- **Caption:** `L6 (+Qwen3-VL-4B) improves 2/3 on TabPFN-4 (Khaadi 1459.8 PKR, Flower 1.3789 LL) & ties Mango (0.0387).`
- **Pause After:** `0.62s`

## 06 · Routing Law & Failures

### `b6_c1` (`figure` → `assets/figures/fig4_native_text_routing_law.png`)
- **Spoken:** Equally important is where external embeddings do not win. On hosted Tab P-F-N four text tables, native text beats external embeddings nineteen to one, and adding B-G-E to short STRABLE codes hurts zero to six. Route hosted text to native, and use Ortho M-M Dual for images and local models.
- **Caption:** `Routing Law: Hosted text-only/codes → L1 Native (19W/1L; +BGE hurts codes 0W/6L); Images/Local → OrthoMM.`
- **Pause After:** `0.26s`

### `b6_c2` (`app_clip` → `tab1_forensics`)
- **Spoken:** Visual forensics also reveals real failures: on Amazon row two-oh-five, a yellow Only From Audible badge tricks DINO v-two into a visual shortcut, and on PetFinder a single-puppy photo hides a three-pup bonded group.
- **Caption:** `Honest Failures: Amazon #205 Audible badge shortcut (3.1→1.7 vs 3.6); PetFinder #4571 single-pup crop.`
- **Pause After:** `0.62s`

## 07 · Zero-Key Reproduction

### `b7_c1` (`outro_card` → `outro_card`)
- **Spoken:** All three hundred eighty-eight Tab P-F-N four calls are audited at four point nine eight million tokens in a repo under ten megabytes. Run make dashboard for Holly's Sorting Room, or make verify offline—with zero API keys.
- **Caption:** `388 audited TabPFN-4 calls (4.98M tokens) · make dashboard & make verify run offline with 0 API keys.`
- **Pause After:** `1.35s`
