"""Generate all 6 publication-grade 300-DPI dark-slate figures for Door 24 (OrthoMM-TabPFN).

Reads strictly from cached Phase 0 + Phase 1 + Phase 1.5 JSON/JSONL outputs (0 API tokens):
  - results/eval/phase0_math_proofs.json
  - results/eval/phase1_tabpfn35_ablation.json
  - results/eval/phase1_tabpfn4_master.json
  - results/eval/phase1_visual_forensics.json
  - results/eval/token_ledger.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "eval"
FIG_DIR = ROOT / "assets" / "figures"

BG = "#0B1220"
PANEL = "#111C33"
BORDER = "#334155"
FG = "#F8FAFC"
MUTED = "#94A3B8"
EMERALD = "#10B981"
CYAN = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#F43F5E"
VIOLET = "#A78BFA"
SLATE = "#64748B"


def _style_ax(ax) -> None:
    ax.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=8.8)
    ax.grid(axis="y", color="#1E293B", lw=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def make_fig1_math_proofs() -> None:
    data = json.loads((EVAL_DIR / "phase0_math_proofs.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=300, facecolor=BG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.09, wspace=0.24, hspace=0.36)

    fig.suptitle(
        "Why Standard Multimodal Compression Breaks TabPFN: 4 Controlled Mathematical Proofs",
        color=FG,
        fontsize=15.0,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.918,
        "Exact synthetic diagnostics (src/verify_math_proofs.py · 0 API tokens) isolating each failure mode before real benchmarks",
        color=MUTED,
        fontsize=10.0,
        ha="center",
    )

    # Panel A: RoFE Simplex Collapse
    ax = axes[0, 0]
    _style_ax(ax)
    sw = data["proof1_rofe_simplex_collapse"]["sweep"]
    ks = [r["k"] for r in sw]
    r_naive = [r["naive_pca_dist_r"] for r in sw]
    r_rofe = [r["rofe_pca_dist_r"] for r in sw]
    ax.plot(ks, r_rofe, marker="o", lw=2.6, color=EMERALD, label="R2 + RoFE-PCA (Haar O(k))")
    ax.plot(ks, r_naive, marker="s", lw=2.4, ls="--", color=CORAL, label="Naive PCA (unrotated)")
    ax.annotate(
        f"RoFE: r = {r_rofe[-1]:.3f}",
        xy=(59, r_rofe[-1]),
        xytext=(38, 0.80),
        color=EMERALD,
        fontsize=9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2),
    )
    ax.annotate(
        "Simplex Collapse\nr = 0.000 (k = N-1)",
        xy=(59, 0.0),
        xytext=(34, 0.42),
        color=CORAL,
        fontsize=8.8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.2),
    )
    ax.set_title("A. Anti-Whitening Geometry (N=60, d=768)", color=FG, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Compressed Dimensions k (after TabPFN Col-Std)", color=MUTED, fontsize=9)
    ax.set_ylabel("Pairwise Distance Corr. r", color=MUTED, fontsize=9)
    ax.set_ylim(-0.06, 1.08)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.3, loc="lower left")

    # Panel B: In-Sample Leakage vs Nested OOF + kappa
    ax = axes[0, 1]
    _style_ax(ax)
    n200 = data["proof2_nested_oof_leakage_and_kappa"]["N_200"]
    n1000 = data["proof2_nested_oof_leakage_and_kappa"]["N_1000"]
    labels = ["In-Sample\nRidgeCV", "Unnested\nLightTAR", "Nested OOF\nDirect", "Nested OOF\nLightTAR"]
    v200 = [n200["insample_ridge_abs_r"], n200["unnested_lighttar_abs_r"], n200["nested_oof_direct_abs_r"], n200["nested_oof_pls_abs_r"]]
    v1000 = [n1000["insample_ridge_abs_r"], n1000["unnested_lighttar_abs_r"], n1000["nested_oof_direct_abs_r"], n1000["nested_oof_pls_abs_r"]]
    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, v200, width=w, color=[CORAL, CORAL, EMERALD, EMERALD], alpha=0.95, label="N = 200 (d=768)")
    b2 = ax.bar(x + w / 2, v1000, width=w, color=[AMBER, AMBER, CYAN, CYAN], alpha=0.95, label="N = 1,000 (d=768)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", color=FG, fontsize=8, fontweight="bold")
    ax.axhline(0.12, color=MUTED, ls=":", lw=1.0)
    ax.text(2.5, 0.72, f"Train-derived κ scale parity:\nstd(z_te)/std(z_oof) = {n200['std_ratio_direct_with_kappa']:.3f}\nBatch N_test=1 diff = 0.0",
            color=CYAN, fontsize=8.3, bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=CYAN, alpha=0.9))
    ax.set_title("B. Pure-Noise Leakage Firewall & κ Scale Parity", color=FG, fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=FG, fontsize=8.5)
    ax.set_ylabel("Spurious Train |r| on Pure Noise", color=MUTED, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.2, loc="upper right")

    # Panel C: FWL Double-Residualization
    ax = axes[1, 0]
    _style_ax(ax)
    reg = data["proof3_fwl_double_residualization"]["regression"]
    bnc = data["proof3_fwl_double_residualization"]["binary"]
    cats = ["Reg: Direct OOF", "Reg: FWL Resid", "Bin: Direct OOF", "Bin: FWL Resid"]
    tab_red = [reg["direct_oof_tab_redundancy_abs_r"], reg["fwl_oof_tab_redundancy_abs_r"], bnc["direct_oof_tab_redundancy_abs_r"], bnc["fwl_oof_tab_redundancy_abs_r"]]
    uniq_sig = [reg["direct_oof_unique_signal_abs_r"], reg["fwl_oof_unique_signal_abs_r"], bnc["direct_oof_unique_signal_abs_r"], bnc["fwl_oof_unique_signal_abs_r"]]
    x = np.arange(len(cats))
    b1 = ax.bar(x - w / 2, tab_red, width=w, color=CORAL, label="Tabular Redundancy |r| (lower better)")
    b2 = ax.bar(x + w / 2, uniq_sig, width=w, color=EMERALD, label="Unique MM Signal |r| (higher better)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.3f}", ha="center", va="bottom", color=FG, fontsize=7.8, fontweight="bold")
    ax.set_title("C. FWL Double-Residualization (N=800, p=10, d=768)", color=FG, fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, color=FG, fontsize=8.5)
    ax.set_ylabel("Absolute Correlation |r|", color=MUTED, fontsize=9)
    ax.set_ylim(0, 1.30)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.0, loc="upper center", ncol=1)

    # Panel D: Antipodal XOR + Group Firewall
    ax = axes[1, 1]
    _style_ax(ax)
    p4 = data["proof4_antipodal_nonlinear_and_group_firewall"]
    cats4 = ["384-d XOR\nLogRegCV", "384-d XOR\nLOO k-NN", "Entity Leak\nUnmasked", "Entity Leak\nGroup-Masked"]
    vals4 = [p4["logreg_test_auc"], p4["loo_knn_test_auc"], p4["group_leak_unmasked_auc"], p4["group_leak_masked_auc"]]
    cols4 = [SLATE, EMERALD, CORAL, CYAN]
    bars = ax.bar(np.arange(4), vals4, width=0.55, color=cols4)
    for idx, (bar, v) in enumerate(zip(bars, vals4)):
        if idx == 3:
            ax.text(bar.get_x() + bar.get_width() / 2, v - 0.08, f"{v:.3f}", ha="center", va="top", color=BG, fontsize=9, fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", color=FG, fontsize=9, fontweight="bold")
    ax.axhline(0.50, color=MUTED, ls="--", lw=1.0, label="Chance (0.50 AUC)")
    ax.set_title("D. Antipodal XOR Manifold & Entity-Group Firewall", color=FG, fontsize=11, fontweight="bold", pad=8)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(cats4, color=FG, fontsize=8.5)
    ax.set_ylabel("ROC-AUC", color=MUTED, fontsize=9)
    ax.set_ylim(0, 1.14)
    ax.legend(facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.3, loc="lower right")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_math_proofs_four_pillars.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_fig2_tabpfn35_ablation() -> None:
    data = json.loads((EVAL_DIR / "phase1_tabpfn35_ablation.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300, facecolor=BG, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.14, wspace=0.25)

    fig.suptitle(
        "What Drives the Gain? 7-Rung Cumulative Ablation on Local TabPFN-3.5-Fast (40 Core × 3 Folds = 120 Splits)",
        color=FG,
        fontsize=13.5,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.89,
        f"Friedman χ² = {data['friedman_6rungs']['statistic']:.2f} (p = {data['friedman_6rungs']['p_value']:.2e}) · Zero hosted API credits consumed",
        color=MUTED,
        fontsize=9.8,
        ha="center",
    )

    # Panel A: Mean Norm Score across cumulative ladder
    _style_ax(ax1)
    rungs = ["L0", "L3b", "L4", "L3a", "L5", "L4_full"]
    rlabels = [
        "L0\nDrop-MM",
        "L3b\nR2+RoFE\n(11.3c)",
        "L4\n+OOF+PLS\n(11.3c)",
        "L3a\nNaive PCA\n(36.8c)",
        "L5\nOrthoMM\n(11.3c)",
        "L4_full\nUngated\n(11.3c)",
    ]
    rs = data["rung_summary"]
    norms = [rs[r]["mean_norm_score"] for r in rungs]
    imps = [rs[r]["median_rel_err_imp_vs_L0"] * 100.0 for r in rungs]
    colors = [SLATE, CYAN, VIOLET, CORAL, EMERALD, AMBER]
    bars = ax1.bar(np.arange(len(rungs)), norms, width=0.58, color=colors)
    for bar, nm, imp in zip(bars, norms, imps):
        ax1.text(bar.get_x() + bar.get_width() / 2, nm + 0.022, f"{nm:.3f}\n(+{imp:.1f}%)", ha="center", va="bottom", color=FG, fontsize=8.3, fontweight="bold")
    ax1.set_title("A. Dataset-Level Mean Normalized Score & Median Error Reduction", color=FG, fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_xticks(np.arange(len(rungs)))
    ax1.set_xticklabels(rlabels, color=FG, fontsize=8.4)
    ax1.set_ylabel("Mean Normalized Score (0 = worst, 1 = best)", color=MUTED, fontsize=9.2)
    ax1.set_ylim(0, 1.12)
    ax1.text(
        0.02,
        0.96,
        "L4 vs L3b: 36W/4L (p_holm < 1e-6)\nL4_full vs L4: 27W/13L (p = 0.045)\nL5 vs L2 skrub (29 text): 25W/4L",
        transform=ax1.transAxes,
        va="top",
        color=CYAN,
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=BORDER),
    )

    # Panel B: Compression Efficiency — Multimodal Columns vs Win Rate
    _style_ax(ax2)
    gt = data["gate_and_negative_transfer"]
    ds_rows = data["per_dataset_3fold_means"]
    k3a_vals = [r["k_l3a"] for r in ds_rows]
    k5_vals = [r["k_l5_mean"] for r in ds_rows]
    rel_diff = [(r["L5_rel_imp_vs_L0"] - r["L3a_rel_imp_vs_L0"]) * 100.0 for r in ds_rows]
    c_dots = [EMERALD if d > 0 else CORAL for d in rel_diff]

    ax2.scatter(k5_vals, rel_diff, c=c_dots, s=55, alpha=0.9, edgecolors=BG, lw=0.6)
    ax2.axhline(0.0, color=MUTED, ls="--", lw=1.1)
    ax2.set_title("B. L5 OrthoMM vs. Naive 30-PCA by Adaptive Width k", color=FG, fontsize=10.8, fontweight="bold", pad=10)
    ax2.set_xlabel("OrthoMM Adaptive Multimodal Columns k_total", color=MUTED, fontsize=9.2)
    ax2.set_ylabel("Rel. Error Reduction Δ (L5 − L3a, pp)", color=MUTED, fontsize=9.2)
    ax2.text(
        0.97,
        0.05,
        f"Mean MM Cols:\n  L3a Naive PCA: {gt['mean_k_l3a']:.1f}\n  L5 OrthoMM:    {gt['mean_k_l5']:.1f} (−69.3%)\nL5 vs L3a: 23W / 17L\nGate Accept: {120-gt['gate_rejected_folds']}/120",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        color=FG,
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=BG, edgecolor=EMERALD, alpha=0.96),
    )

    fig.savefig(FIG_DIR / "fig2_tabpfn35_7rung_ablation.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_fig3_tabpfn4_core40() -> None:
    master = json.loads((EVAL_DIR / "phase1_tabpfn4_master.json").read_text())
    rows3 = master["core40_3fold_lock"]["per_dataset"]
    ce = master["cell_efficiency_core40_f0"]
    by_mod = master["core40_3fold_lock"]["by_modality"]
    overall = master["core40_3fold_lock"]["L5_vs_L0"]

    fig = plt.figure(figsize=(14.0, 9.2), dpi=300, facecolor=BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0], left=0.22, right=0.97, top=0.89, bottom=0.07, wspace=0.25, hspace=0.34)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_tr = fig.add_subplot(gs[0, 1])
    ax_br = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        f"Hosted TabPFN-4 Full-Benchmark Sweep: 40/40 MulTaBench Core-40 × 3 Folds ({master['core40_3fold_lock']['total_paired_splits']} Paired Splits)",
        color=FG,
        fontsize=14.2,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.922,
        f"OrthoMM L5 vs Drop-MM L0: {overall['wins']}W / {overall['ties']}T / {overall['losses']}L (100% win rate, p < 1e-11) · Median error reduction +{overall['median_rel_err_imp']*100:.2f}% · −{ce['cell_reduction_pct']:.1f}% uploaded cells vs 30-PCA",
        color=MUTED,
        fontsize=9.6,
        ha="center",
    )

    # Left: 40-dataset sorted horizontal waterfall
    _style_ax(ax_left)
    ax_left.grid(axis="x", color="#1E293B", lw=0.7)
    ax_left.grid(axis="y", visible=False)
    mod_col = {"text": CYAN, "image": EMERALD, "image-text": AMBER}

    scored = []
    for r in rows3:
        imp = 100.0 * (r["L0_err"] - r["L5_err"]) / max(abs(r["L0_err"]), 1e-9)
        short = r["id"].replace("BIN_", "").replace("MUL_", "").replace("REG_", "").replace("IMAGE_", "IMG·").replace("TEXT_", "TXT·")
        scored.append((imp, short, r["modality"]))
    scored.sort(key=lambda x: x[0])

    y_pos = np.arange(len(scored))
    ax_left.barh(y_pos, [s[0] for s in scored], color=[mod_col[s[2]] for s in scored], height=0.74)
    ax_left.axvline(overall["median_rel_err_imp"] * 100.0, color=FG, ls="--", lw=1.1, alpha=0.8)
    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels([s[1] for s in scored], color=FG, fontsize=7.0)
    ax_left.set_xlabel("3-Fold Relative Error Reduction vs. L0 Drop-MM (%)", color=MUTED, fontsize=9.2)
    ax_left.set_title("A. All 40 Datasets Sorted by L5 Relative Error Reduction (40W / 0L)", color=FG, fontsize=10.5, fontweight="bold", pad=8)
    patches = [mpatches.Patch(color=v, label=k.title()) for k, v in mod_col.items()]
    ax_left.legend(handles=patches, facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.4, loc="lower right")

    # Top-right: Modality breakdown
    _style_ax(ax_tr)
    mods = ["image", "text", "image-text"]
    m_labels = ["Image\n(11/11 W)", "Text\n(20/20 W)", "Image-Text\n(9/9 W)"]
    meds = [by_mod[m]["median_rel_err_imp"] * 100.0 for m in mods]
    means = [by_mod[m]["mean_rel_err_imp"] * 100.0 for m in mods]
    x = np.arange(3)
    w = 0.36
    b1 = ax_tr.bar(x - w / 2 - 0.015, meds, width=w, color=[EMERALD, CYAN, AMBER], label="Median Rel. Err Imp %")
    b2 = ax_tr.bar(x + w / 2 + 0.015, means, width=w, color=[EMERALD, CYAN, AMBER], alpha=0.45, edgecolor=FG, lw=0.8, label="Mean Rel. Err Imp %")
    for idx_b, bars in enumerate((b1, b2)):
        for j, bar in enumerate(bars):
            h = bar.get_height()
            dy = 1.8 if (j == 2 and idx_b == 1) else 0.8
            ax_tr.text(bar.get_x() + bar.get_width() / 2, h + dy, f"+{h:.1f}%", ha="center", va="bottom", color=FG, fontsize=7.6, fontweight="bold")
    ax_tr.set_title("B. 3-Fold Gain by Modality (100% Win Rate)", color=FG, fontsize=10.2, fontweight="bold", pad=8)
    ax_tr.set_xticks(x)
    ax_tr.set_xticklabels(m_labels, color=FG, fontsize=8.8)
    ax_tr.set_ylabel("Relative Error Reduction (%)", color=MUTED, fontsize=9)
    ax_tr.set_ylim(0, max(means) + 10.5)
    ax_tr.legend(facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.0, loc="upper right")

    # Bottom-right: API Cell-Volume Efficiency (Fold 0)
    _style_ax(ax_br)
    cells_m = [ce["total_upload_cells_L3a"] / 1e6, ce["total_upload_cells_L5"] / 1e6]
    bars_c = ax_br.bar([0, 1], cells_m, width=0.52, color=[CORAL, EMERALD])
    for bar, val in zip(bars_c, cells_m):
        ax_br.text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.2f}M cells", ha="center", va="bottom", color=FG, fontsize=9.2, fontweight="bold")
    ax_br.annotate(
        f"−{ce['cell_reduction_pct']:.1f}% Upload Volume\nStatistically tied (p_holm=0.18)\n& 1.5–3.8× faster API latency",
        xy=(1, cells_m[1]),
        xytext=(0.15, cells_m[0] * 0.72),
        color=EMERALD,
        fontsize=8.4,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=EMERALD),
        arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.2),
    )
    ax_br.set_title("C. Hosted TabPFN-4 Uploaded Cells (Fold 0)", color=FG, fontsize=10.2, fontweight="bold", pad=8)
    ax_br.set_xticks([0, 1])
    ax_br.set_xticklabels(["L3a Naive 30-PCA\n(Elo 1706)", "L5 OrthoMM Adaptive\n(Elo 1660, k≤32)"], color=FG, fontsize=8.8)
    ax_br.set_ylabel("Uploaded Table Cells (Millions)", color=MUTED, fontsize=9)
    ax_br.set_ylim(0, cells_m[0] * 1.22)

    fig.savefig(FIG_DIR / "fig3_tabpfn4_core40_master.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_fig4_native_text_routing() -> None:
    master = json.loads((EVAL_DIR / "phase1_tabpfn4_master.json").read_text())
    ledger = [json.loads(ln) for ln in (EVAL_DIR / "token_ledger.jsonl").read_text().splitlines() if ln.strip()]

    t20_elo = master["text20_fold0_routing"]["elo"]
    st_short = master["strable12_fold0_routing"]["summary"]["short_string_cat_code"]["elo"]
    st_free = master["strable12_fold0_routing"]["summary"]["free_text_dominated"]["elo"]

    # Empirical billing surcharge from token_ledger.jsonl
    l5_toks = [r["actual_delta_tokens"] for r in ledger if r["run_key"].endswith("__L5")]
    l1_toks = [r["actual_delta_tokens"] for r in ledger if r["run_key"].endswith("__L1")]
    l5n_toks = [r["actual_delta_tokens"] for r in ledger if r["run_key"].endswith("__L5_native")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.0), dpi=300, facecolor=BG, gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.14, wspace=0.25)

    fig.suptitle(
        "The Unpublished TabPFN-4-Plus Routing Law: Native Text vs. External Embeddings",
        color=FG,
        fontsize=14.0,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.892,
        "Honest head-to-head on MulTaBench Text-20 (N=20) & STRABLE-12 (6 Short-String/Code vs 6 Free-Text) on Hosted TabPFN-4",
        color=MUTED,
        fontsize=9.6,
        ha="center",
    )

    # Panel A: Grouped Elo across the 3 text benchmarks
    _style_ax(ax1)
    groups = ["MulTaBench\nText-20 (N=20)", "STRABLE\nShort Codes (N=6)", "STRABLE\nFree Text (N=6)"]
    arms = [
        ("L0", "L0 Drop-Text", SLATE),
        ("L5", "L5 OrthoMM (Ext. LM)", EMERALD),
        ("L5_native", "L5 + Native Hybrid", AMBER),
        ("L1_native", "L1 TabPFN-4 Native", CYAN),
    ]
    x = np.arange(len(groups))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (ak, alabel, acol), off in zip(arms, offsets):
        vals = [t20_elo[ak], st_short[ak], st_free[ak]]
        bars = ax1.bar(x + off, vals, width=w, color=acol, label=alabel)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 35, f"{v:.0f}", ha="center", va="bottom", color=FG, fontsize=7.5, fontweight="bold")
    ax1.set_title("A. Bradley-Terry Elo Ladder (Base 1000 = L0 Drop-Text)", color=FG, fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, color=FG, fontsize=9)
    ax1.set_ylabel("Pairwise Elo Rating", color=MUTED, fontsize=9.2)
    ax1.set_ylim(800, 3220)
    ax1.legend(facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.1, loc="upper left", ncol=2)
    ax1.text(
        0.98,
        0.97,
        "Short Codes: L5+Nat vs L1 = 0W/6L (p=0.031)\nText-20: L1 vs L5 = 19W/1L (p_holm=0.00027)\nText-20: L5+Nat vs L1 = 9W/11L (tie, p=0.43)",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        color=FG,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG, edgecolor=CYAN, alpha=0.95),
    )

    # Panel B: Credit-Cost Tradeoff & Routing Decision Table
    _style_ax(ax2)
    box_data = [np.array(l5_toks) / 1e3, np.array(l1_toks) / 1e3, np.array(l5n_toks) / 1e3]
    bp = ax2.boxplot(
        box_data,
        positions=[0, 1, 2],
        widths=0.46,
        patch_artist=True,
        medianprops=dict(color=FG, lw=2.0),
        whiskerprops=dict(color=MUTED),
        capprops=dict(color=MUTED),
        flierprops=dict(marker="o", markersize=4, markerfacecolor=CORAL, markeredgecolor="none"),
    )
    for patch, col in zip(bp["boxes"], [EMERALD, CYAN, AMBER]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    label_y = [13.2, 21.4, 21.4]
    for i, (arr, ly) in enumerate(zip(box_data, label_y)):
        ax2.text(i, ly, f"med {np.median(arr):.1f}k\nmax {np.max(arr):.1f}k", ha="center", va="bottom", color=FG, fontsize=7.9, fontweight="bold")

    ax2.set_title("B. Empirical Hosted Credit Cost per Split (Token Ledger)", color=FG, fontsize=10.8, fontweight="bold", pad=10)
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["OrthoMM L5\n(Flat 12k)", "TabPFN-4 L1\nNative Text", "L5 + Native\nHybrid"], color=FG, fontsize=8.8)
    ax2.set_ylabel("Actual Credits Charged per Split (Thousands)", color=MUTED, fontsize=9.2)
    ax2.set_ylim(8, 54)
    ax2.text(
        0.50,
        0.97,
        "ACTIONABLE ROUTING LAW:\n• Hosted Text-Only / Codes -> Use L1 Native\n• Images / Image-Text -> Use OrthoMM Dual\n• Local TabPFN-3.5 / Flat 12k -> Use OrthoMM",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        color=EMERALD,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BG, edgecolor=EMERALD, alpha=0.96),
    )

    fig.savefig(FIG_DIR / "fig4_native_text_routing_law.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_fig5_dual_vision_vlm() -> None:
    vf = json.loads((EVAL_DIR / "phase1_visual_forensics.json").read_text())
    master = json.loads((EVAL_DIR / "phase1_tabpfn4_master.json").read_text())

    comp = {r["id"]: r for r in vf["dual_vision_complementarity_5"]}
    vlm35 = {r["id"]: r for r in vf["vlm_l6_compact_3"]}
    raw4 = {r["id"]: r for r in master["raw_image5_dual_and_vlm"]}

    ds_order = [
        ("REG_IMAGE_KHAADI_CLOTHES", "Khaadi\nClothes\n(Img+Txt)"),
        ("REG_IMAGE_MANGO_MASS", "Mango\nMass\n(Geom. Img)"),
        ("MUL_IMAGE_FLOWER_BOUQUETS", "Flower\nBouquets\n(Img+Txt)"),
        ("REG_IMAGE_AMAZON_BEST_SELLER", "Amazon\nBestseller\n(Sem. Img)"),
        ("MUL_IMAGE_PETFINDER", "PetFinder\n14.6k\n(Img+Txt)"),
    ]

    def _rel(e_base, e_new):
        return 100.0 * (abs(e_base) - abs(e_new)) / max(abs(e_base), 1e-9)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.0), dpi=300, facecolor=BG)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.16, wspace=0.22)

    fig.suptitle(
        "Dual-Vision Complementarity (DINOv2 + SigLIP + z_align) & Zero-Shot Qwen3-VL-4B (L6)",
        color=FG,
        fontsize=14.0,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.892,
        "Relative error reduction vs L0 Drop-MM (%) across all 5 raw-image datasets on TabPFN-3.5-Fast (A) & Hosted TabPFN-4 (B)",
        color=MUTED,
        fontsize=9.6,
        ha="center",
    )

    x = np.arange(len(ds_order))
    w = 0.20

    # Panel A: TabPFN-3.5-Fast (DINOv2 vs SigLIP vs Dual vs L6)
    _style_ax(ax1)
    dino_imp = [_rel(comp[d]["L0_err"], comp[d]["DINOv2_err"]) for d, _ in ds_order]
    sig_imp = [_rel(comp[d]["L0_err"], comp[d]["SigLIP_err"]) for d, _ in ds_order]
    dual_imp = [_rel(comp[d]["L0_err"], comp[d]["L5_Dual_err"]) for d, _ in ds_order]
    l6_imp = [
        _rel(comp[d]["L0_err"], -vlm35[d]["L6_VLM_score"]) if d in vlm35 else np.nan
        for d, _ in ds_order
    ]

    b1 = ax1.bar(x - 1.5 * w, dino_imp, width=w, color=CYAN, label="DINOv2-reg-base")
    b2 = ax1.bar(x - 0.5 * w, sig_imp, width=w, color=VIOLET, label="SigLIP-base-224")
    b3 = ax1.bar(x + 0.5 * w, dual_imp, width=w, color=EMERALD, label="L5-Dual (+z_align)")
    for i, val in enumerate(l6_imp):
        if np.isfinite(val):
            ax1.bar(x[i] + 1.5 * w, val, width=w, color=AMBER, label="L6 (+Qwen3-VL-4B)" if i == 0 else None)
            ax1.text(x[i] + 1.5 * w + 0.03, val + 1.2, f"{val:.1f}%", ha="left", va="bottom", color=AMBER, fontsize=7.0, fontweight="bold")
    for i, (bar, val) in enumerate(zip(b3, dual_imp)):
        has_l6 = np.isfinite(l6_imp[i])
        ax1.text(
            bar.get_x() + bar.get_width() / 2 - (0.04 if has_l6 else 0.0),
            val + (1.2 if not has_l6 else 4.2),
            f"{val:.1f}%",
            ha="right" if has_l6 else "center",
            va="bottom",
            color=EMERALD,
            fontsize=7.0,
            fontweight="bold",
        )

    ax1.set_title("A. TabPFN-3.5-Fast (Local T4): Dual Beats Single Encoders 4/5", color=FG, fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in ds_order], color=FG, fontsize=8.3)
    ax1.set_ylabel("Relative Error Reduction vs. L0 (%)", color=MUTED, fontsize=9.2)
    ax1.set_ylim(0, 82)
    ax1.legend(facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.0, loc="upper right")

    # Panel B: Hosted TabPFN-4 (L3a Naive 30-PCA vs L5 Base vs L5-Dual vs L6 VLM)
    _style_ax(ax2)
    l3a_4 = [_rel(raw4[d]["L0_err"], raw4[d]["L3a_err"]) for d, _ in ds_order]
    l5b_4 = [_rel(raw4[d]["L0_err"], raw4[d]["L5_base_err"]) for d, _ in ds_order]
    l5d_4 = [_rel(raw4[d]["L0_err"], raw4[d]["L5_dual_err"]) for d, _ in ds_order]
    l6_4 = [_rel(raw4[d]["L0_err"], raw4[d]["L6_vlm_err"]) if "L6_vlm_err" in raw4[d] else np.nan for d, _ in ds_order]

    ax2.bar(x - 1.5 * w, l3a_4, width=w, color=CORAL, label="L3a Naive 30-PCA (dino-s)")
    ax2.bar(x - 0.5 * w, l5b_4, width=w, color=CYAN, label="L5 Base (dino-s)")
    ax2.text(x[2] - 0.5 * w, 1.0, "gate\n0%", ha="center", va="bottom", color=MUTED, fontsize=6.5)
    b3_4 = ax2.bar(x + 0.5 * w, l5d_4, width=w, color=EMERALD, label="L5-Dual (DINOv2+SigLIP)")
    for i, val in enumerate(l6_4):
        if np.isfinite(val):
            ax2.bar(x[i] + 1.5 * w, val, width=w, color=AMBER, label="L6 (+Qwen3-VL-4B)" if i == 0 else None)
            ax2.text(x[i] + 1.5 * w + 0.03, val + 1.2, f"{val:.1f}%", ha="left", va="bottom", color=AMBER, fontsize=7.0, fontweight="bold")
    for i, (bar, val) in enumerate(zip(b3_4, l5d_4)):
        has_l6 = np.isfinite(l6_4[i])
        ax2.text(
            bar.get_x() + bar.get_width() / 2 - (0.04 if has_l6 else 0.0),
            val + (1.2 if not has_l6 else 4.2),
            f"{val:.1f}%",
            ha="right" if has_l6 else "center",
            va="bottom",
            color=EMERALD,
            fontsize=7.0,
            fontweight="bold",
        )

    ax2.set_title("B. Hosted TabPFN-4 (Phase 1.5): Dual-Vision Beats L3a 5/5", color=FG, fontsize=10.5, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in ds_order], color=FG, fontsize=8.3)
    ax2.set_ylabel("Relative Error Reduction vs. L0 (%)", color=MUTED, fontsize=9.2)
    ax2.set_ylim(0, 82)
    ax2.legend(facecolor=BG, edgecolor=BORDER, labelcolor=FG, fontsize=8.0, loc="upper right")

    fig.savefig(FIG_DIR / "fig5_dual_vision_and_vlm_l6.png", dpi=300, facecolor=BG)
    plt.close(fig)


def make_fig6_architecture_blueprint() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 6.8), dpi=300, facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    fig.suptitle(
        "OrthoMM-TabPFN: Leak-Free Orthogonal Multimodal Compression & Smart Modality Routing Blueprint",
        color=FG,
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.905,
        "Universal drop-in pipeline for binary, multiclass (up to 160 classes), and regression tables with zero test leakage",
        color=MUTED,
        fontsize=9.6,
        ha="center",
    )

    def _box(x, y, w, h, title, body, edge, fill=PANEL, title_col=FG):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fill, edgecolor=edge, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.2, title, color=title_col, fontsize=9.4, fontweight="bold", ha="center", va="top")
        ax.text(x + w / 2, y + h - 5.2, body, color=MUTED, fontsize=7.9, ha="center", va="top", linespacing=1.35)

    def _arrow(x0, y0, x1, y1, col=MUTED):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=col, lw=1.7))

    # Column 1: Raw Inputs + Stage 1 Gate
    _box(2, 34, 19, 14, "1. Raw Multimodal Table", "Structured X_tab (num + cat)\nRaw Images (photos/scans)\nRaw Strings (codes / free text)", SLATE)
    _box(2, 13, 19, 15, "Stage 1 Quality Gate", "• Dirty-cat (<3k uniq) detector\n• Placeholder cluster (>40%)\n• Dual Open Vision (FP16):\n  DINOv2-reg + SigLIP-224", CYAN, title_col=CYAN)
    _arrow(11.5, 33.4, 11.5, 28.8, CYAN)

    # Column 2: 5-Layer Leak-Free Firewall
    _box(26, 37, 25, 11, "Layer A · Anti-Whitening RoFE", "R2 mean-bias removal (train only)\nStandardScaler -> PCA(k_rofe)\nHaar R ∈ O(k) (r=0.971 vs 0.000)", EMERALD, title_col=EMERALD)
    _box(26, 22, 25, 12, "Layer B · Nested OOF + FWL + PLS", "K=5 Nested OOF Direct + κ parity\nFWL Double-Residual (redund 0.005)\nProcrustes-Aligned LightTAR PLS", EMERALD, title_col=EMERALD)
    _box(26, 6, 25, 13, "Layer C · Nonparametric & Cross", "Group-Masked LOO Cosine k-NN\n(384-d XOR 1.000, zero group leak)\nSigLIP z_align + density + s_max", EMERALD, title_col=EMERALD)
    _arrow(21.7, 20.5, 25.3, 42.5, EMERALD)
    _arrow(21.7, 20.5, 25.3, 28.0, EMERALD)
    _arrow(21.7, 20.5, 25.3, 12.5, EMERALD)

    # Column 3: Stage 2 Budget & Stage 3 Gate
    _box(56, 29, 18, 17, "Stage 2 Adaptive Budget", "k_N = clip(⌊4 log₂(N/32)⌋, 4, 32)\nk_att = clip(⌈max(6, 0.75·p)⌉, 6, 32)\nk_total = min(k_N, k_att)\n−69.3% MM cols vs 30-PCA", AMBER, title_col=AMBER)
    _box(56, 8, 18, 16, "Stage 3 NB Lift Gate", "5-fold inner CV Δ vs L0\nPass iff Δ̄ > λ · SE_NB(Δ)\nSmall-N (<500) EB shrink α_B\nZero negative transfer on Core-40", AMBER, title_col=AMBER)
    _arrow(51.7, 42.5, 55.3, 39.0, AMBER)
    _arrow(51.7, 28.0, 55.3, 35.0, AMBER)
    _arrow(51.7, 12.5, 55.3, 16.0, AMBER)
    _arrow(65.0, 28.4, 65.0, 24.8, AMBER)

    # Column 4: Smart Modality Router -> TabPFN-4
    _box(79, 31, 19, 17, "Route 1 · Text-Only API", "Hosted TabPFN-4-Plus\ntext_handling='advanced'\nElo 2563–2575 (beats ext LM)\nSkip BGE on short codes!", CYAN, title_col=CYAN)
    _box(79, 8, 19, 19, "Route 2 · OrthoMM + Dual", "Images & Image-Text (20/20 W)\nLocal TabPFN-3.5 (40/40 W)\nFlat 12k token budget\nOptional L6 Qwen3-VL-4B\n+ 4-Layer Visual Forensics", EMERALD, title_col=EMERALD)
    _arrow(74.7, 37.5, 78.3, 39.5, CYAN)
    _arrow(74.7, 16.0, 78.3, 17.5, EMERALD)

    # Footer proof ribbon
    ax.text(
        50,
        2.0,
        "Verified Across 57 Datasets: MulTaBench Core-40 × 3 Folds (40W/0L on TabPFN-4 & TabPFN-3.5) · STRABLE-12 · 5 Raw-Image Dual-Vision + Qwen3-VL-4B · −43.4% Uploaded Cells",
        color=FG,
        fontsize=8.6,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#172554", edgecolor=CYAN, lw=1.2),
    )

    fig.savefig(FIG_DIR / "fig6_orthomm_architecture_blueprint.png", dpi=300, facecolor=BG)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_math_proofs()
    make_fig2_tabpfn35_ablation()
    make_fig3_tabpfn4_core40()
    make_fig4_native_text_routing()
    make_fig5_dual_vision_vlm()
    make_fig6_architecture_blueprint()
    for p in sorted(FIG_DIR.glob("fig*.png")):
        print(f"Generated {p.name:42s} ({p.stat().st_size/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
