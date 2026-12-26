"""Holly's Sorting Room — Interactive Dashboard for OrthoMM-TabPFN (Advent of TabPFN-4 Door 24).

Zero external API calls, zero GPU dependencies, zero raw dataset reads.
Loads strictly from cached JSON/JSONL evaluation artifacts and tracked PNGs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from orthomm.budget_gate import compute_adaptive_budget

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "eval"
FIG_DIR = ROOT / "assets" / "figures"
FORENSICS_DIR = ROOT / "assets" / "forensics"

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


st.set_page_config(
    page_title="Holly's Sorting Room · OrthoMM-TabPFN (Door 24)",
    page_icon="🎁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #0B1220; color: #F8FAFC; }
      div[data-testid="stMetric"] {
        background-color: #111C33;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 12px 16px;
      }
      div[data-testid="stMetricValue"] { color: #F8FAFC; font-weight: 700; }
      div[data-testid="stMetricLabel"] { color: #94A3B8; }
      .hero-banner {
        background: linear-gradient(135deg, #111C33 0%, #0F2942 100%);
        border: 1px solid #1E3A5F;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
      }
      .pill-emerald {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(16,185,129,0.16); border: 1px solid #10B981;
        color: #10B981; font-size: 12px; font-weight: 600; margin-right: 6px;
      }
      .pill-coral {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(244,63,94,0.16); border: 1px solid #F43F5E;
        color: #F43F5E; font-size: 12px; font-weight: 600; margin-right: 6px;
      }
      .pill-cyan {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        background: rgba(56,189,248,0.16); border: 1px solid #38BDF8;
        color: #38BDF8; font-size: 12px; font-weight: 600; margin-right: 6px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict:
    math_proofs = json.loads((EVAL_DIR / "phase0_math_proofs.json").read_text())
    ablation35 = json.loads((EVAL_DIR / "phase1_tabpfn35_ablation.json").read_text())
    master4 = json.loads((EVAL_DIR / "phase1_tabpfn4_master.json").read_text())
    forensics = json.loads((EVAL_DIR / "phase1_visual_forensics.json").read_text())
    ledger_rows = [
        json.loads(line)
        for line in (EVAL_DIR / "token_ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return {
        "math_proofs": math_proofs,
        "ablation35": ablation35,
        "master4": master4,
        "forensics": forensics,
        "ledger": ledger_rows,
    }


def _style_ax(ax) -> None:
    ax.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=8.8)
    ax.grid(axis="x", color="#1E293B", lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def render_header(arts: dict) -> None:
    m4 = arts["master4"]
    lock = m4["core40_3fold_lock"]["L5_vs_L0"]
    ce = m4["cell_efficiency_core40_f0"]
    tok = m4["token_ledger_summary"]
    st.markdown(
        """
        <div class="hero-banner">
          <span class="pill-cyan">ADVENT OF TABPFN-4 · DOOR 24</span>
          <span class="pill-emerald">ZERO-KEY OFFLINE DASHBOARD</span>
          <h2 style="margin:8px 0 4px 0; color:#F8FAFC;">Holly's Sorting Room — OrthoMM-TabPFN Multimodal Lab</h2>
          <p style="margin:0; color:#94A3B8; font-size:14px;">
            Leak-free orthogonal multimodal compression (R2+RoFE · Nested OOF + FWL · Procrustes LightTAR · Group-Masked LOO k-NN · Adaptive Budget Gate)
            benchmarked across <b>57 datasets</b> (MulTaBench Core-40 × 3 folds, STRABLE-12, 5 Raw-Image Dual-Vision + Qwen3-VL-4B).
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("TabPFN-4 Core-40 (3-Fold)", f"{lock['wins']}W / {lock['losses']}L", f"+{lock['median_rel_err_imp']*100:.2f}% med err cut")
    c2.metric("Uploaded Cells vs 30-PCA", f"-{ce['cell_reduction_pct']:.1f}%", f"{ce['total_upload_cells_L5']/1e6:.2f}M vs {ce['total_upload_cells_L3a']/1e6:.2f}M")
    c3.metric("TabPFN-4 Dual-Vision", "5 / 5 Wins", "Beats 30-PCA & L5-Base")
    c4.metric("TabPFN-3.5 Friedman χ²", f"{arts['ablation35']['friedman_6rungs']['statistic']:.1f}", "p = 1.60e-27 (120 splits)")
    c5.metric("Audited API Ledger", f"{tok['cumulative_phase1_actual_tokens']/1e6:.2f}M", f"{tok['total_calls_cached']} cached calls")


def render_tab1_forensics(arts: dict) -> None:
    st.subheader("Visual Forensic Gallery: What TabPFN Actually Sees")
    cards = arts["forensics"]["forensic_cards_10"]

    c_filt, c_sel = st.columns([1.0, 2.2])
    with c_filt:
        kind_filter = st.radio(
            "Forensic Category",
            ["All (10)", "Top Rescues (6)", "Honest Failures (4)"],
            horizontal=True,
            key="forensic_kind_radio",
        )
    if kind_filter.startswith("Top Rescues"):
        shown = [c for c in cards if c["kind"] == "rescue"]
    elif kind_filter.startswith("Honest Failures"):
        shown = [c for c in cards if c["kind"] == "failure"]
    else:
        shown = cards

    labels = [
        f"Card {c['card_id']:02d} · [{c['kind'].upper()}] {c['dataset'].replace('REG_IMAGE_', '').replace('MUL_IMAGE_', '')} (row #{c['test_idx']})"
        for c in shown
    ]
    with c_sel:
        selected_label = st.selectbox("Select Held-Out Test Case", labels, key="forensic_card_select")
    card = shown[labels.index(selected_label)]

    badge_cls = "pill-emerald" if card["kind"] == "rescue" else "pill-coral"
    badge_txt = "RESCUE · L5 FIXED L0 ERROR" if card["kind"] == "rescue" else "HONEST FAILURE · L5 OVER-CORRECTED"
    st.markdown(
        f'<span class="{badge_cls}">{badge_txt}</span> '
        f'<span class="pill-cyan">{card["dataset"]} · row #{card["test_idx"]}</span>',
        unsafe_allow_html=True,
    )

    col_img, col_meta = st.columns([1.45, 1.0])
    with col_img:
        img_path = FORENSICS_DIR / card["filename"]
        if img_path.exists():
            st.image(str(img_path), caption=f"{card['filename']} · {card['flip_headline']}", width="stretch")
        else:
            st.warning(f"Missing forensic image: {card['filename']}")

    with col_meta:
        k1, k2 = st.columns(2)
        k1.metric("Prediction Flip", card["flip_headline"])
        k2.metric("Layer-1 Improvement Δ", f"{card['delta_i']:+.3f}")

        st.markdown("**Layer 3 · Nearest-Neighbor Shift (`L0` -> `L5`)**")
        n1, n2 = st.columns(2)
        n1.info(f"L0 Tabular Neighbors:\n`{card['layer3_l0_neighbors']}`")
        n2.success(f"L5 OrthoMM Neighbors:\n`{card['layer3_l5_neighbors']}`")

        st.markdown("**Layer 2 · Exact Modality Block Attribution**")
        attrib = card["layer2_modality_attribution"]
        names = list(attrib.keys())
        vals = [float(attrib[k]) for k in names]
        fig, ax = plt.subplots(figsize=(5.6, 2.7), dpi=180, facecolor=BG)
        _style_ax(ax)
        y_pos = np.arange(len(names))
        bar_cols = [EMERALD if v >= 0 else CORAL for v in vals]
        ax.barh(y_pos, vals, color=bar_cols, height=0.62)
        ax.axvline(0.0, color=MUTED, lw=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, color=FG, fontsize=8.5)
        ax.set_xlabel("Attribution Contribution", color=MUTED, fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.markdown("**Layer 4 · Causal Occlusion & Alignment Takeaway**")
        st.caption(
            f"{card['layer4_note']}  |  Cross-modal `z_align = {card['z_align_str']}`, nearest-neighbor `s_max = {card['s_max']:.3f}`"
        )


def render_tab2_benchmarks(arts: dict) -> None:
    st.subheader("Full 40-Dataset Benchmark & 7-Rung Cumulative Ablation Lab")
    c_eng, c_mod, c_task, c_q = st.columns([1.3, 1.0, 1.0, 1.2])
    with c_eng:
        engine = st.radio(
            "Backbone",
            ["Hosted TabPFN-4 (40×3 = 120 splits)", "Local TabPFN-3.5-Fast (7-Rung Ablation)"],
            horizontal=False,
            key="bench_engine_radio",
        )
    with c_mod:
        mod_filt = st.selectbox("Modality Filter", ["All", "text", "image", "image-text"], key="bench_mod_sel")
    with c_task:
        task_filt = st.selectbox("Task Filter", ["All", "binary", "multiclass", "regression"], key="bench_task_sel")
    with c_q:
        search_q = st.text_input("Search Dataset ID", value="", placeholder="e.g. KHAADI, PETFINDER, WINE", key="bench_search")

    if engine.startswith("Hosted TabPFN-4"):
        m4 = arts["master4"]
        rows3 = m4["core40_3fold_lock"]["per_dataset"]
        f0_map = {r["id"]: r for r in m4["core40_fold0"]["per_dataset"]}
        ab35_map = {r["id"]: r for r in arts["ablation35"]["per_dataset_3fold_means"]}

        records = []
        for r in rows3:
            imp = 100.0 * (r["L0_err"] - r["L5_err"]) / max(abs(r["L0_err"]), 1e-9)
            f0 = f0_map[r["id"]]
            a35 = ab35_map[r["id"]]
            records.append(
                {
                    "Dataset": r["id"],
                    "Modality": r["modality"],
                    "Task": r["task"],
                    "Metric": r["metric"],
                    "Folds": r["n_paired_folds"],
                    "L0_Err": round(r["L0_err"], 4),
                    "L5_Err": round(r["L5_err"], 4),
                    "Rel_Err_Cut_%": round(imp, 2),
                    "Cols_L3a": f0["cols_L3a"],
                    "Cols_L5": f0["cols_L5"],
                    "Gate_Pass": f"{a35['gate_pass_folds']}/3",
                }
            )
        df = pd.DataFrame(records)
        if mod_filt != "All":
            df = df[df["Modality"] == mod_filt]
        if task_filt != "All":
            df = df[df["Task"] == task_filt]
        if search_q.strip():
            df = df[df["Dataset"].str.contains(search_q.strip(), case=False, na=False)]
        df = df.sort_values("Rel_Err_Cut_%", ascending=False).reset_index(drop=True)

        k1, k2, k3, k4 = st.columns(4)
        wins = int((df["Rel_Err_Cut_%"] > 0).sum())
        k1.metric("Filtered Datasets", f"{len(df)} / 40")
        k2.metric("L5 Win Rate vs L0", f"{wins}W / {len(df)-wins}L" if len(df) else "0W / 0L")
        k3.metric("Median Rel. Error Cut", f"+{df['Rel_Err_Cut_%'].median():.2f}%" if len(df) else "N/A")
        k4.metric("Mean Adaptive Width (L5 vs L3a)", f"{df['Cols_L5'].mean():.1f} vs {df['Cols_L3a'].mean():.1f}" if len(df) else "N/A")

        if len(df):
            fig, ax = plt.subplots(figsize=(10.5, max(2.8, 0.27 * len(df) + 0.8)), dpi=180, facecolor=BG)
            _style_ax(ax)
            mod_col = {"text": CYAN, "image": EMERALD, "image-text": AMBER}
            df_plot = df.iloc[::-1]
            y_pos = np.arange(len(df_plot))
            ax.barh(y_pos, df_plot["Rel_Err_Cut_%"], color=[mod_col[m] for m in df_plot["Modality"]], height=0.72)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(df_plot["Dataset"], color=FG, fontsize=7.6)
            ax.set_xlabel("TabPFN-4 3-Fold Relative Error Reduction vs L0 Drop-MM (%)", color=MUTED, fontsize=8.8)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        st.dataframe(df, width="stretch", hide_index=True)
        with st.expander("View Publication Figure 3 (Hosted TabPFN-4 Core-40 Master Sweep)"):
            st.image(str(FIG_DIR / "fig3_tabpfn4_core40_master.png"), width="stretch")
    else:
        ab = arts["ablation35"]
        rs = ab["rung_summary"]
        gt = ab["gate_and_negative_transfer"]
        rows = ab["per_dataset_3fold_means"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Friedman χ² (6 Rungs)", f"{ab['friedman_6rungs']['statistic']:.2f}", f"p = {ab['friedman_6rungs']['p_value']:.2e}")
        k2.metric("L5 vs L3a (30-PCA)", "23W / 17L", f"Mean cols {gt['mean_k_l5']:.1f} vs {gt['mean_k_l3a']:.1f} (-69.3%)")
        k3.metric("L5 vs L2 skrub (29 text)", f"{rs['L2_text_subset']['L5_wins_vs_L2']}W / {29 - rs['L2_text_subset']['L5_wins_vs_L2']}L")
        k4.metric("Stage-3 Gate Accept", f"{120 - gt['gate_rejected_folds']} / 120", "0/40 neg transfer")

        st.image(str(FIG_DIR / "fig2_tabpfn35_7rung_ablation.png"), width="stretch")

        records = []
        for r in rows:
            records.append(
                {
                    "Dataset": r["id"],
                    "Modality": r["modality"],
                    "Task": r["task"],
                    "k_L3a": r["k_l3a"],
                    "k_L5": round(r["k_l5_mean"], 1),
                    "Gate": f"{r['gate_pass_folds']}/3",
                    "L3b_Norm": round(r["L3b_norm"], 3),
                    "L4_Norm": round(r["L4_norm"], 3),
                    "L3a_Norm": round(r["L3a_norm"], 3),
                    "L5_Norm": round(r["L5_norm"], 3),
                    "L5_Cut_%": round(r["L5_rel_imp_vs_L0"] * 100.0, 2),
                }
            )
        df = pd.DataFrame(records)
        if mod_filt != "All":
            df = df[df["Modality"] == mod_filt]
        if task_filt != "All":
            df = df[df["Task"] == task_filt]
        if search_q.strip():
            df = df[df["Dataset"].str.contains(search_q.strip(), case=False, na=False)]
        st.dataframe(df.sort_values("L5_Cut_%", ascending=False), width="stretch", hide_index=True)


def render_tab3_routing_and_vision(arts: dict) -> None:
    st.subheader("Unpublished TabPFN-4-Plus Native Text Routing Law & Dual-Vision / VLM Lab")
    m4 = arts["master4"]
    vf = arts["forensics"]

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("### 1. Native Text vs. External LM Routing Law")
        text_scope = st.selectbox(
            "Select Text Benchmark Scope",
            ["MulTaBench Text-20 (N=20)", "STRABLE Short Codes (N=6)", "STRABLE Free Text (N=6)"],
            key="routing_scope_sel",
        )
        if text_scope.startswith("MulTaBench"):
            elo = m4["text20_fold0_routing"]["elo"]
            rows = m4["text20_fold0_routing"]["per_dataset"]
            note = "L1 Native beats L5 Ext. LM 19W/1L (p_holm=0.00027); L5+Native hybrid ties L1 (9W/11L, p=0.43)."
            tbl = pd.DataFrame(
                [
                    {
                        "Dataset": r["id"],
                        "L0_Err": round(r["L0_err"], 4),
                        "L5_ExtLM": round(r["L5_err"], 4),
                        "L1_Native": round(r["L1_native_err"], 4),
                        "L5+Native": round(r["L5_native_err"], 4),
                    }
                    for r in rows
                ]
            )
        elif "Short Codes" in text_scope:
            elo = m4["strable12_fold0_routing"]["summary"]["short_string_cat_code"]["elo"]
            rows = [r for r in m4["strable12_fold0_routing"]["per_table"] if r["group"] == "short_string_cat_code"]
            note = "CRITICAL FINDING: Adding external BGE embeddings to short codes HURTS TabPFN-4 Native 0W/6L (p=0.031)!"
            tbl = pd.DataFrame(
                [
                    {
                        "Table": r["table"],
                        "L0_Err": round(r["L0_err"], 4),
                        "L2_skrub": round(r["L2_skrub_err"], 4),
                        "L5_ExtLM": round(r["L5_err"], 4),
                        "L1_Native": round(r["L1_native_err"], 4),
                        "L5+Native": round(r["L5_native_err"], 4),
                    }
                    for r in rows
                ]
            )
        else:
            elo = m4["strable12_fold0_routing"]["summary"]["free_text_dominated"]["elo"]
            rows = [r for r in m4["strable12_fold0_routing"]["per_table"] if r["group"] == "free_text_dominated"]
            note = "Hosted L1 Native wins 6/6 vs L5 Ext LM (p=0.031), billing median 16.9k (max 40.3k) vs flat 12.0k credits."
            tbl = pd.DataFrame(
                [
                    {
                        "Table": r["table"],
                        "L0_Err": round(r["L0_err"], 4),
                        "L2_skrub": round(r["L2_skrub_err"], 4),
                        "L5_ExtLM": round(r["L5_err"], 4),
                        "L1_Native": round(r["L1_native_err"], 4),
                        "L5+Native": round(r["L5_native_err"], 4),
                    }
                    for r in rows
                ]
            )

        e1, e2, e3 = st.columns(3)
        e1.metric("L1 Native Elo", f"{elo['L1_native']:.0f}")
        e2.metric("L5+Native Elo", f"{elo['L5_native']:.0f}")
        e3.metric("L5 Ext. LM Elo", f"{elo['L5']:.0f}")
        st.info(note)
        st.dataframe(tbl, width="stretch", hide_index=True)

    with col_right:
        st.markdown("### 2. 5 Raw-Image Dual-Vision & Qwen3-VL-4B (L6)")
        vis_engine = st.radio(
            "Vision Benchmark Engine",
            ["Hosted TabPFN-4 (Phase 1.5 — Dual Beats L3a 5/5)", "Local TabPFN-3.5-Fast (Dual Beats Single 4/5)"],
            key="vision_engine_radio",
        )
        if vis_engine.startswith("Hosted TabPFN-4"):
            raw4 = m4["raw_image5_dual_and_vlm"]
            vdf = pd.DataFrame(
                [
                    {
                        "Dataset": r["id"].replace("REG_IMAGE_", "").replace("MUL_IMAGE_", ""),
                        "Metric": r["metric"],
                        "L0": round(r["L0_err"], 4),
                        "L3a_30PCA": round(r["L3a_err"], 4),
                        "L5_Base": round(r["L5_base_err"], 4),
                        "L5_Dual": round(r["L5_dual_err"], 4),
                        "L6_VLM": round(r["L6_vlm_err"], 4) if "L6_vlm_err" in r else None,
                    }
                    for r in raw4
                ]
            )
            st.success(
                "On Hosted TabPFN-4, L5-Dual (DINOv2-reg + SigLIP-224 + z_align) beats BOTH L3a Naive 30-PCA AND L5 Base on **5 / 5 (100%)** raw-image datasets; L6 Qwen3-VL-4B improves 2/3 (Khaadi +42.2 PKR, Flower -0.0027 LL)."
            )
            st.dataframe(vdf, width="stretch", hide_index=True)
        else:
            comp = vf["dual_vision_complementarity_5"]
            vlm_map = {r["id"]: r for r in vf["vlm_l6_compact_3"]}
            vdf = pd.DataFrame(
                [
                    {
                        "Dataset": r["id"].replace("REG_IMAGE_", "").replace("MUL_IMAGE_", ""),
                        "Metric": r["metric"],
                        "L0": round(r["L0_err"], 4),
                        "DINOv2": round(r["DINOv2_err"], 4),
                        "SigLIP": round(r["SigLIP_err"], 4),
                        "L5_Dual": round(r["L5_Dual_err"], 4),
                        "L6_VLM": round(-vlm_map[r["id"]]["L6_VLM_score"], 4) if r["id"] in vlm_map else None,
                    }
                    for r in comp
                ]
            )
            st.success(
                "On TabPFN-3.5-Fast, Dual Open Vision beats both single vision encoders 4/5 times (geometry-heavy Mango favors DINOv2; text-rich Amazon Bestseller favors SigLIP)."
            )
            st.dataframe(vdf, width="stretch", hide_index=True)

    c_f4, c_f5 = st.columns(2)
    with c_f4:
        st.image(str(FIG_DIR / "fig4_native_text_routing_law.png"), width="stretch")
    with c_f5:
        st.image(str(FIG_DIR / "fig5_dual_vision_and_vlm_l6.png"), width="stretch")


def render_tab4_math_budget_ledger(arts: dict) -> None:
    st.subheader("Live Adaptive Budget Calculator, 4 Math Proofs & Audited 388-Call Token Ledger")

    col_calc, col_honest = st.columns([1.25, 1.0])
    with col_calc:
        st.markdown("### Live Stage-2 Adaptive Column Budget Law")
        s1, s2 = st.columns(2)
        n_train = s1.slider("Training Rows (N_train)", min_value=50, max_value=10000, value=1200, step=50, key="budget_n_slider")
        p_tab = s2.slider("Structured Tabular Columns (p_tab)", min_value=0, max_value=100, value=12, step=1, key="budget_p_slider")
        n_mods = st.radio("External Modalities (1 = Image or Text, 2 = Image+Text)", [1, 2], horizontal=True, key="budget_mods_radio")

        spec = compute_adaptive_budget(n_train=n_train, p_tab=p_tab, task="regression")
        k_total = spec["k_total"]
        k_core = spec["k_core"]
        k_rofe = spec["k_rofe"]
        att_share = 100.0 * k_total / max(p_tab + k_total, 1)
        pca_cols = 30 * n_mods
        pca_share = 100.0 * pca_cols / max(p_tab + pca_cols, 1)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("k_N (Row Cap)", f"{spec['k_N']}")
        m2.metric("k_att (Attention Cap)", f"{spec['k_att']}")
        m3.metric("Adaptive k_total", f"{k_total}", f"vs {pca_cols} Naive 30-PCA")
        m4.metric("MM Attention Share", f"{att_share:.1f}%", f"Naive 30-PCA: {pca_share:.1f}%")
        st.caption(
            f"Allocation: `k_core = {k_core}` (OOF + FWL + Procrustes PLS + LOO k-NN + Surface/Align) + `k_rofe = {k_rofe}` (R2+RoFE Haar-rotated residual subspace)."
        )

    with col_honest:
        st.markdown("### Explicit Honest Limitations & Negative Results")
        st.warning(
            """
            1. **Hosted Text-Only Tables:** TabPFN-4 `text_handling="advanced"` (`L1 Native`) beats external BGE/E5 embeddings `19W/1L` on `Text-20` (`p_holm=0.00027`) and `11W/1L` on `STRABLE-12` (`p=0.0049`). Adding BGE to short codes hurts `0W/6L` (`p=0.031`) — route text-only hosted tables directly to Native unless capped at flat `12k` credits.
            2. **Base-Embedding `L5` vs `L3a`:** Using MulTaBench's older cached `dino-small`, `L5` ties `L3a` statistically on hosted TabPFN-4 (`18W/22L, p_holm=0.179`) while cutting upload cells `-43.4%`; upgrading to `L5-Dual` (`DINOv2-reg + SigLIP-224`) flips hosted TabPFN-4 to **`5/5` wins** over `L3a`.
            3. **`L6` VLM ROI:** Zero-shot `Qwen3-VL-4B` took `598–884s` on T4 per compact set and helped semantic pricing/style (`Khaadi`, `Flower`) but tied physical geometry (`Mango` mass).
            4. **4 Honest Failure Cards:** Visual forensics explicitly exposes cases where multimodal embeddings over-corrected tabular cues (`Amazon #205`, `PetFinder #4571`, `Flower #22`, `Khaadi #61`).
            """
        )

    with st.expander("View 4 Controlled Mathematical Proofs (Figure 1) & Architecture Blueprint (Figure 6)", expanded=True):
        c_p1, c_p6 = st.columns(2)
        with c_p1:
            st.image(str(FIG_DIR / "fig1_math_proofs_four_pillars.png"), width="stretch")
        with c_p6:
            st.image(str(FIG_DIR / "fig6_orthomm_architecture_blueprint.png"), width="stretch")

    st.markdown("### Audited Hosted TabPFN-4 Token Ledger (`388` Cached Calls · `4,977,110` Tokens)")
    ledger = arts["ledger"]
    parsed_rows = []
    for r in ledger:
        parts = str(r.get("run_key", "")).split("__")
        parsed_rows.append(
            {
                "scope": parts[0] if len(parts) > 0 else "other",
                "dataset": parts[1] if len(parts) > 1 else r.get("run_key", ""),
                "fold": parts[2] if len(parts) > 2 else "",
                "arm": parts[3] if len(parts) > 3 else "",
                "n_train": r.get("n_train", 0),
                "n_test": r.get("n_test", 0),
                "n_cols": r.get("n_cols", 0),
                "actual_delta_tokens": r.get("actual_delta_tokens", 0),
                "wall_sec": round(float(r.get("wall_sec", 0.0)), 2),
            }
        )
    ldf = pd.DataFrame(parsed_rows)
    scope_opts = ["All"] + sorted(ldf["scope"].unique().tolist())
    sel_scope = st.selectbox("Filter Ledger by Experiment Scope", scope_opts, key="ledger_scope_sel")
    if sel_scope != "All":
        ldf_view = ldf[ldf["scope"] == sel_scope]
    else:
        ldf_view = ldf
    l1, l2, l3 = st.columns(3)
    l1.metric("Paid Ledger Calls Shown", f"{len(ldf_view)}")
    l2.metric("Actual Tokens Charged", f"{int(ldf_view['actual_delta_tokens'].sum()):,}")
    l3.metric("Median / Max Call Cost", f"{int(ldf_view['actual_delta_tokens'].median()):,} / {int(ldf_view['actual_delta_tokens'].max()):,}")
    st.dataframe(ldf_view, width="stretch", hide_index=True)


def main() -> None:
    arts = load_artifacts()
    render_header(arts)
    t1, t2, t3, t4 = st.tabs(
        [
            "🔍 Visual Forensic Gallery",
            "📊 40-Dataset & 7-Rung Lab",
            "🧭 Routing Law & Dual-Vision/VLM",
            "📐 Math Proofs, Budget & Ledger",
        ]
    )
    with t1:
        render_tab1_forensics(arts)
    with t2:
        render_tab2_benchmarks(arts)
    with t3:
        render_tab3_routing_and_vision(arts)
    with t4:
        render_tab4_math_budget_ledger(arts)


if __name__ == "__main__":
    main()
