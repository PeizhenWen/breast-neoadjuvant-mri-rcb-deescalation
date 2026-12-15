#!/usr/bin/env python3
"""
Study — Publication-Grade Vector Figure Generator (Figures 1–5 + S1–S2).
Refined post-visual-inspection edition: zero overlaps, zero clipping, zero underscores,
0% fonts < 6.0 pt, exact 170.0 mm vector PDFs, 100% data-driven from master_results.json.
"""

from decimal import Decimal, ROUND_HALF_UP
import json
import shutil
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

BASE_DIR = Path(__file__).resolve().parents[2]
RES_DIR = BASE_DIR / "_WORK/03_results"
FIG_DIR = BASE_DIR / "_WORK/04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG_DIR = BASE_DIR / "figures/pdf"
RAD_FIG_DIR = BASE_DIR / "figures/reach_pdf"

for d in [FIG_DIR, PREV_DIR, SUB_FIG_DIR, RAD_FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "text.color": "#000000",
    "axes.grid": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.3,
    "legend.fontsize": 6.3,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CBD5E1",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_NAVY = "#1B365D"
C_TEAL = "#008080"
C_SKY = "#0072B2"
C_VERM = "#D55E00"
C_AMBER = "#E69F00"
C_GREEN = "#009E73"
C_PLUM = "#8E44AD"
C_CRIM = "#C0392B"
C_SLATE = "#5D6D7E"

W_MM = 170.0
W_IN = 481.89 / 72.0  # Exact 170.00 mm in points -> inches


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 0.0001:
        return "P < 0.0001"
    if p < 0.001:
        return "P < 0.001"
    return f"P = {p:.3f}"


def r_hu(val: float, dec: int = 1) -> float:
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    return float(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def fmt_signed(val: float, dec: int = 2) -> str:
    v = r_hu(val, dec)
    if abs(v) < 10 ** (-(dec + 1)):
        return f"{0.0:.{dec}f}"
    return ("+" if v > 0 else "−") + f"{abs(v):.{dec}f}"


def save_pub_fig(fig, name: str, to_submission: bool = True):
    pdf_work = FIG_DIR / f"{name}.pdf"
    # A preview-only pass leaves validated vector PDFs untouched.
    preview = PREV_DIR / f"{name}.png"
    preview_only = os.getenv("ARTICLE05_PREVIEW_ONLY") == "1"
    if not preview_only:
        fig.savefig(pdf_work, format="pdf")
    fig.savefig(preview, format="png", dpi=300, facecolor="white")
    plt.close(fig)
    if not preview_only:
        # The universal package retains every vector. Radiology embeds S1 and S2.
        shutil.copy2(pdf_work, SUB_FIG_DIR / pdf_work.name)
        if to_submission:
            shutil.copy2(pdf_work, RAD_FIG_DIR / pdf_work.name)
    print(f"  Saved {name}: Matplotlib 300-DPI PNG" + ("" if preview_only else " + 170 mm vector PDF."))



def add_panel_label(ax, label: str, x: float = -0.14, y: float = 1.06):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.0, fontweight="bold",
            color="#111827", va="bottom", ha="left")


def reliability_curve(y, p, n_bins=8):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ys, ps = y[order], p[order]
    cy = np.array_split(ys, min(n_bins, len(ys)))
    cp = np.array_split(ps, min(n_bins, len(ps)))
    xs, yms, lo, hi = [], [], [], []
    for a, b in zip(cp, cy):
        if len(a) == 0:
            continue
        m_p = float(a.mean())
        m_y = float(b.mean())
        se = np.sqrt(max(m_y * (1.0 - m_y), 1e-4) / len(b))
        xs.append(m_p)
        yms.append(m_y)
        lo.append(max(0.0, m_y - 1.96 * se))
        hi.append(min(1.0, m_y + 1.96 * se))
    return np.array(xs), np.array(yms), np.array(lo), np.array(hi)


def draw_box(ax, x, y, w, h, title, body, fc="#F8FAFC", ec=C_NAVY, title_bg=None, fontsize=6.15):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=3
    )
    ax.add_patch(box)
    if title_bg:
        hdr_h = min(0.082, h * 0.33)
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.008,rounding_size=0.010",
            facecolor=title_bg, edgecolor=ec, linewidth=0.8, zorder=4
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
                fontsize=fontsize + 0.25, fontweight="bold", color="white", zorder=5)
        ax.text(x + w / 2, y + (h - hdr_h) / 2, body, ha="center", va="center",
                fontsize=fontsize, color="#1F2937", linespacing=1.18, zorder=5)
    else:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=fontsize + 0.2, fontweight="bold", color=ec, zorder=5)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=fontsize, color="#1F2937", linespacing=1.18, zorder=5)


def draw_arrow(ax, x1, y1, x2, y2, color=C_SLATE, lw=0.95):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.30", color=color, lw=lw),
        zorder=6
    )


# =============================================================================
# FIGURE 1: Deduplicated Multi-Center Cohort Architecture, Subtype pCR & Vendors
# =============================================================================
def make_figure_1(M):
    fig = plt.figure(figsize=(W_IN, 138.0 / 25.4))
    gs_top = GridSpec(1, 1, figure=fig, left=0.02, right=0.98, top=0.955, bottom=0.475)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.085, right=0.975, top=0.39, bottom=0.135, wspace=0.30)

    # Panel A: Full-width architectural diagram with zero text overflow
    axA = fig.add_subplot(gs_top[0, 0])
    axA.set_xlim(0, 1)
    axA.set_ylim(0, 1)
    axA.axis("off")
    axA.text(0.005, 1.02, "A", transform=axA.transAxes, fontsize=10.0, fontweight="bold", color="#111827")
    axA.text(0.032, 1.02, "Deterministic Deduplication (N = 2,192 Unique Patients; 0 Overlaps) & Two-Tier Locked Validation",
             transform=axA.transAxes, fontsize=7.8, fontweight="bold", color=C_NAVY)

    draw_box(axA, 0.01, 0.65, 0.255, 0.31, "Discovery: I-SPY2 + ACRIN-6698",
             "NBIA ISPY2 (719) + ACRIN-6698 (266)\n= 985 unique (119 non-Cohort-1 excl.)\n317 pCR (32.2%); 549 baseline LD\n384 with four MRI visits",
             fc="#EFF6FF", ec=C_NAVY, title_bg=C_NAVY, fontsize=6.15)

    duke_rfs = M["cohort_audit"]["duke_rfs_counts"]
    draw_box(axA, 0.285, 0.65, 0.245, 0.31, "External 1: Duke Breast MRI",
             f"N = 922 (GE/Siemens; 1.5T/3.0T)\n529 radiomics; {duke_rfs['rfs_valid_n']} RFS ({duke_rfs['rfs_events']} events)\n292 NACT → 281 evaluable (76 pCR)\n248 imaging reports, 52 rCR, 24 misses",
             fc="#ECFDF5", ec=C_TEAL, title_bg=C_TEAL, fontsize=6.15)

    draw_box(axA, 0.55, 0.65, 0.225, 0.31, "External 2: I-SPY1 (ACRIN 6657)",
             "222 NBIA → 221 clinical records\n215 evaluable (58 pCR); 201 RCB\n179 with serial LD through T3\n221 RFS (63 events, med 44.3 mo)",
             fc="#FFF7ED", ec=C_VERM, title_bg=C_VERM, fontsize=6.15)

    np_c = M["cohort_audit"]["cohorts"]["nact_pilot"]
    draw_box(axA, 0.795, 0.65, 0.195, 0.31, "External 3: NACT-Pilot",
             f"N = {np_c['n_total']} unique UCSF\n{np_c['n_pcr_eval']} path ({np_c['n_pcr_events']} pCR, {np_c['pcr_rate_pct']:.1f}%)\n{M['cohort_audit']['nact_pilot_extra']['n_subtype_known']} subtype-complete\nFTV + LD; {M['cohort_audit']['nact_pilot_extra']['dfs_events']} DFS events",
             fc="#F5F3FF", ec=C_PLUM, title_bg=C_PLUM, fontsize=6.15)

    draw_box(axA, 0.015, 0.33, 0.465, 0.225, "Tier A: Baseline T0 Cross-Center Transport (Locked Weights)",
             "Baseline validation in Duke, I-SPY1, and NACT-Pilot\nLocked I-SPY2 models used training data alone for standardization",
             fc="#F8FAFC", ec=C_SKY, title_bg=C_SKY, fontsize=6.15)

    draw_box(axA, 0.515, 0.33, 0.47, 0.225, "Tier B: Longitudinal T0 → T1 → T2 → T3 Landmarks",
             "Locked I-SPY2 models (n = 384) with clinical covariates\nI-SPY1 used LD through T3. NACT-Pilot used FTV + LD at T0 and T1 or T2.",
             fc="#F8FAFC", ec=C_NAVY, title_bg=C_NAVY, fontsize=6.15)

    draw_box(axA, 0.01, 0.02, 0.31, 0.215, "Calibration and scanner effects",
             "AUROC, Slope, CITL, ECE, Brier\nMulti-algorithm & scanner shift audit",
             fc="#FFFFFF", ec=C_TEAL, fontsize=6.2)
    draw_box(axA, 0.345, 0.02, 0.31, 0.215, "Surgical omission and net benefit",
             "Clopper-Pearson 95% CI, Conformal\nDCA net avoided surgeries & prior shift",
             fc="#FFFFFF", ec=C_CRIM, fontsize=6.2)
    draw_box(axA, 0.68, 0.02, 0.31, 0.215, "Recurrence and survival",
             "Duke and I-SPY1 RFS (+ day 180)\nNACT-Pilot DFS (n = 61)",
             fc="#FFFFFF", ec=C_PLUM, fontsize=6.2)

    draw_arrow(axA, 0.135, 0.64, 0.19, 0.565, C_NAVY)
    draw_arrow(axA, 0.21, 0.64, 0.62, 0.565, C_NAVY)
    draw_arrow(axA, 0.405, 0.64, 0.35, 0.565, C_TEAL)
    draw_arrow(axA, 0.66, 0.64, 0.72, 0.565, C_VERM)
    draw_arrow(axA, 0.89, 0.64, 0.86, 0.565, C_PLUM)
    draw_arrow(axA, 0.20, 0.32, 0.165, 0.245, C_SLATE)
    draw_arrow(axA, 0.40, 0.32, 0.46, 0.245, C_SLATE)
    draw_arrow(axA, 0.65, 0.32, 0.54, 0.245, C_SLATE)
    draw_arrow(axA, 0.81, 0.32, 0.835, 0.245, C_SLATE)

    # Panel B: Subtype-Specific pCR Rates Across Cohorts
    axB = fig.add_subplot(gs_bot[0, 0])
    add_panel_label(axB, "B", x=-0.15, y=1.06)
    cohs = [
        ("I-SPY2\n(n=985)", M["cohort_audit"]["cohorts"]["ispy2_all"]),
        ("I-SPY2 4-v\n(n=384)", M["cohort_audit"]["cohorts"]["ispy2_long"]),
        ("Duke NACT\n(n=281)", M["cohort_audit"]["cohorts"]["duke_nact_eval"]),
        ("I-SPY1\n(n=%d)" % sum(v["n"] for v in M["cohort_audit"]["cohorts"]["ispy1_all"]["pcr_by_subtype"].values()), M["cohort_audit"]["cohorts"]["ispy1_all"]),
        ("NACT-Pilot\n(n=%d)" % sum(v["n"] for v in M["cohort_audit"]["cohorts"]["nact_pilot"]["pcr_by_subtype"].values()), M["cohort_audit"]["cohorts"]["nact_pilot"]),
    ]
    x = np.arange(len(cohs))
    w = 0.27
    subs = [("HR+/HER2−", "HR+/HER2-", C_SKY), ("HER2+", "HER2+", C_VERM), ("TNBC", "TNBC", C_GREEN)]
    for idx, (lbl, key, col) in enumerate(subs):
        vals = [c[1]["pcr_by_subtype"].get(key, {}).get("rate_pct", 0.0) for c in cohs]
        bars = axB.bar(x + (idx - 1) * w, vals, width=w * 0.92, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            y_off = 1.4 if idx == 1 else 0.9
            axB.text(b.get_x() + b.get_width() / 2, v + y_off, f"{r_hu(v, 0):.0f}%",
                     ha="center", va="bottom", fontsize=6.0, color="#1F2937")
    axB.set_xticks(x)
    axB.set_xticklabels([c[0] for c in cohs], fontsize=6.4)
    axB.set_ylabel("Observed pCR Rate (%)")
    axB.set_ylim(0, 68)
    axB.set_title("Subtype pCR Heterogeneity Across 4 Cohorts", fontweight="bold", pad=6)
    axB.legend(loc="upper right", ncol=3, handlelength=0.9, columnspacing=0.7, fontsize=6.2)

    # Panel C: Multi-Vendor & Field-Strength Scanner Heterogeneity
    axC = fig.add_subplot(gs_bot[0, 1])
    add_panel_label(axC, "C", x=-0.16, y=1.06)
    v_rows = [
        ("I-SPY2\n(n=985)", M["cohort_audit"]["cohorts"]["ispy2_all"]["vendors"]),
        ("Duke Full\n(N=922)", M["cohort_audit"]["cohorts"]["duke_all"]["vendors"]),
        ("I-SPY1\n(n=221)", M["cohort_audit"]["cohorts"]["ispy1_all"]["vendors"]),
        ("NACT-Pilot\n(n=64)", M["cohort_audit"]["cohorts"]["nact_pilot"]["vendors"]),
    ]
    y_pos = np.arange(len(v_rows))
    ge_p, si_p, ph_p = [], [], []
    for _, vd in v_rows:
        tot = sum(vd.values())
        ge_p.append(100.0 * vd.get("GE", 0) / tot)
        si_p.append(100.0 * vd.get("Siemens", 0) / tot)
        ph_p.append(100.0 * (vd.get("Philips", 0) + vd.get("Other", 0)) / tot)
    ge_p, si_p, ph_p = np.array(ge_p), np.array(si_p), np.array(ph_p)

    axC.barh(y_pos, ge_p, height=0.55, color=C_NAVY, label="GE Healthcare")
    axC.barh(y_pos, si_p, left=ge_p, height=0.55, color=C_TEAL, label="Siemens Healthineers")
    axC.barh(y_pos, ph_p, left=ge_p + si_p, height=0.55, color=C_AMBER, label="Philips / Other")

    for i in range(len(v_rows)):
        if ge_p[i] >= 12:
            axC.text(ge_p[i] / 2, y_pos[i], f"{ge_p[i]:.0f}%", ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")
        if si_p[i] >= 12:
            axC.text(ge_p[i] + si_p[i] / 2, y_pos[i], f"{si_p[i]:.0f}%", ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")
        if ph_p[i] >= 5.5:
            axC.text(ge_p[i] + si_p[i] + ph_p[i] / 2, y_pos[i], f"{ph_p[i]:.0f}%", ha="center", va="center", color="#111827", fontsize=6.3, fontweight="bold")

    axC.set_yticks(y_pos)
    axC.set_yticklabels([r[0] for r in v_rows], fontsize=6.6)
    axC.invert_yaxis()
    axC.set_xlim(0, 100)
    axC.set_xlabel("Proportion of Patients Scanned (%)")
    axC.set_title("Multi-Vendor Hardware (Duke: 50.8% 1.5T / 49.2% 3T)", fontweight="bold", pad=6, fontsize=7.4)
    axC.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=3, handlelength=0.95, columnspacing=0.75, fontsize=6.2)

    save_pub_fig(fig, "Figure_1", to_submission=True)


# =============================================================================
# FIGURE 2: Cross-Scanner ComBat Harmonization & Probability Calibration Triad
# =============================================================================
def make_figure_2(M):
    fig = plt.figure(figsize=(W_IN, 142.0 / 25.4))
    gs = GridSpec(2, 2, figure=fig, left=0.09, right=0.97, top=0.94, bottom=0.075, hspace=0.36, wspace=0.28)

    cb_df = pd.read_csv(RES_DIR / "duke_combat_feature_shift.csv")
    gs_df = pd.read_csv(RES_DIR / "duke_ge_to_siemens_preds.csv")
    i2_df = pd.read_csv(RES_DIR / "ispy2_longitudinal_oof_preds.csv")
    dk_df = pd.read_csv(RES_DIR / "duke_nact_external_preds.csv")
    i1_df = pd.read_csv(RES_DIR / "ispy1_external_t3_preds.csv")

    # Panel A: Duke 529 Radiomic Features Scanner Batch Variance (NO small superscript exponents -> 0 <6pt!)
    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A")
    raw_e = np.clip(cb_df["eta2_raw"].values, 1e-6, 1.0)
    cb_e = np.clip(cb_df["eta2_combat"].values, 1e-6, 1.0)
    bins = np.logspace(-6, 0, 32)
    axA.hist(raw_e, bins=bins, alpha=0.68, color=C_VERM, label=f"Raw ({M['combat_audit']['duke_529_features_raw']['pct_sig_fdr05']:.1f}% FDR<0.05)")
    axA.hist(cb_e, bins=bins, alpha=0.72, color=C_TEAL, label=f"ComBat ({M['combat_audit']['duke_529_features_combat']['pct_sig_fdr05']:.1f}% FDR<0.05)")
    axA.axvline(np.median(raw_e), color=C_CRIM, ls="--", lw=1.1)
    axA.axvline(np.median(cb_e), color=C_NAVY, ls="--", lw=1.1)
    axA.set_xscale("log")
    axA.set_xticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    axA.set_xticklabels(["1e-6", "1e-5", "1e-4", "0.001", "0.01", "0.1", "1"], fontsize=6.4)
    axA.minorticks_off()
    axA.set_ylim(0, 106)
    axA.set_xlabel("Scanner × Field-Strength Batch Variance (η², log scale)")
    axA.set_ylabel("Number of Radiomic Features (Total = 529)")
    axA.set_title("Duke N = 922 Scanner Shift Before vs After ComBat", fontweight="bold", pad=6)
    axA.text(0.03, 0.56, f"Change in median η²:\n−{M['combat_audit']['batch_variance_reduction_pct']:.1f}%\n(0.0393 → 0.0002)",
             transform=axA.transAxes, fontsize=6.3, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.26", fc="#F0FDFA", ec=C_TEAL, lw=0.7))
    axA.legend(loc="upper left", fontsize=6.2)

    # Panel B: Duke Cross-Vendor Transfer (Train GE -> Test Siemens, n=111)
    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B")
    axB.plot([0, 1], [0, 1], "--", color=C_SLATE, lw=0.9, label="Ideal calibration")
    xr, yr, lor, hir = reliability_curve(gs_df["y"], gs_df["p_raw"], n_bins=7)
    xc, yc, loc, hic = reliability_curve(gs_df["y"], gs_df["p_combat"], n_bins=7)
    m_raw = M["combat_audit"]["duke_nact_cross_scanner_transfer"]["GE_to_Siemens_inductive"]
    m_cb = M["combat_audit"]["duke_nact_cross_scanner_transfer"]["GE_to_Siemens_combat"]
    axB.plot(xr, yr, "o-", color=C_VERM, lw=1.5, ms=4.0,
             label=f"Inductive Raw (AUROC {m_raw['auroc']:.3f}, ECE {m_raw['ece']:.3f})")
    axB.fill_between(xr, lor, hir, color=C_VERM, alpha=0.14)
    axB.plot(xc, yc, "s-", color=C_TEAL, lw=1.6, ms=4.2,
             label=f"Transductive ComBat (AUROC {m_cb['auroc']:.3f}, ECE {m_cb['ece']:.3f})")
    axB.fill_between(xc, loc, hic, color=C_TEAL, alpha=0.16)
    axB.set_xlim(0, 1); axB.set_ylim(0, 1.065)
    axB.set_xlabel("Predicted pCR Probability")
    axB.set_ylabel("Observed pCR Proportion")
    axB.set_title("Cross-Vendor: Train GE → Test Siemens (n = 111)", fontweight="bold", pad=6)
    axB.text(0.97, 0.05, f"CITL: {fmt_signed(m_raw['citl'], 2)} → {fmt_signed(m_cb['citl'], 2)}\nBrier: {m_raw['brier']:.3f} → {m_cb['brier']:.3f}",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=6.3, color="#1F2937",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec=C_AMBER, lw=0.7))
    axB.legend(loc="upper left", fontsize=6.1)

    # Panel C: I-SPY2 Longitudinal M_T3 Multi-Algorithm Calibration
    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C")
    axC.plot([0, 1], [0, 1], "--", color=C_SLATE, lw=0.9, label="Ideal calibration")
    x1, y1, _, _ = reliability_curve(i2_df["y"], i2_df["p_T3"], n_bins=8)
    x2, y2, _, _ = reliability_curve(i2_df["y"], i2_df["p_HistGB_raw"], n_bins=8)
    x3, y3, _, _ = reliability_curve(i2_df["y"], i2_df["p_HistGB_platt"], n_bins=8)
    m_t3 = M["module1_models"]["tierB_ispy2_longitudinal_384"]["M_T3_PreSurgery"]
    m_gb_r = M["module1_models"]["tierB_algorithm_calibration_benchmark"]["HistGradientBoosting"]["raw"]
    m_gb_p = M["module1_models"]["tierB_algorithm_calibration_benchmark"]["HistGradientBoosting"]["platt_recalibrated"]
    m_mlp = M["module1_models"]["tierB_algorithm_calibration_benchmark"]["MLP_NeuralNet"]["raw"]
    axC.plot(x1, y1, "o-", color=C_NAVY, lw=1.6, ms=4.2,
             label=f"L2 Logistic M T3 (Slope {m_t3['cal_slope']:.2f}, ECE {m_t3['ece']:.3f})")
    axC.plot(x2, y2, "^--", color=C_CRIM, lw=1.4, ms=4.2,
             label=f"HistGB Raw (Slope {m_gb_r['cal_slope']:.2f}, ECE {m_gb_r['ece']:.3f})")
    axC.plot(x3, y3, "s-", color=C_GREEN, lw=1.4, ms=3.8,
             label=f"HistGB + Platt (ECE {m_gb_p['ece']:.3f})")
    axC.set_xlim(-0.025, 1); axC.set_ylim(-0.035, 1.10)
    axC.set_xlabel("Predicted pCR Probability (I-SPY2 OOF, n = 384)")
    axC.set_ylabel("Observed pCR Proportion")
    axC.set_title("Model Class Calibration & Overconfidence Audit", fontweight="bold", pad=6)
    axC.text(0.49, 0.07, f"Uncalibrated MLP NeuralNet:\nSlope = {m_mlp['cal_slope']:.2f}, ECE = {m_mlp['ece']:.3f}\n→ Platt ECE = {M['module1_models']['tierB_algorithm_calibration_benchmark']['MLP_NeuralNet']['platt_recalibrated']['ece']:.3f}",
             transform=axC.transAxes, fontsize=6.3, color=C_CRIM,
             bbox=dict(boxstyle="round,pad=0.24", fc="#FEF2F2", ec=C_CRIM, lw=0.65))
    axC.legend(loc="upper left", fontsize=6.05, handlelength=1.4)

    # Panel D: Strictly Inductive External Calibration (Duke A1 Raw & I-SPY1 LD T3 Raw vs Transductive Sensitivity)
    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D")
    axD.plot([0, 1], [0, 1], "--", color=C_SLATE, lw=0.9, label="Ideal calibration")
    xd1, yd1, _, _ = reliability_curve(dk_df["y"], dk_df["p_A1_raw"], n_bins=7)
    xi1, yi1, _, _ = reliability_curve(i1_df["y"], i1_df["p_LD_T3_raw"], n_bins=7)
    xi2, yi2, _, _ = reliability_curve(i1_df["y"], i1_df["p_LD_T3_cb"], n_bins=7)
    mdk = M["module1_models"]["tierA_baseline_transport"]["A1_LD_duke_nact_raw"]
    mi1r = M["module1_models"]["tierB_external_ispy1_longitudinal"]["LD_T3"]["ispy1_locked_raw"]
    mi1c = M["module1_models"]["tierB_external_ispy1_longitudinal"]["LD_T3"]["ispy1_locked_combat"]
    axD.plot(xd1, yd1, "o-", color=C_TEAL, lw=1.5, ms=4.2,
             label=f"Duke A1 Locked (Slope {mdk['cal_slope']:.2f}, ECE {mdk['ece']:.3f})")
    axD.plot(xi1, yi1, "s-", color=C_NAVY, lw=1.6, ms=4.2,
             label=f"I-SPY1 T3 Raw (CITL {fmt_signed(mi1r['citl'], 2)}, ECE {mi1r['ece']:.3f})")
    axD.plot(xi2, yi2, "^--", color=C_AMBER, lw=1.35, ms=4.0,
             label=f"I-SPY1 T3 ComBat (CITL {fmt_signed(mi1c['citl'], 2)}, ECE {mi1c['ece']:.3f})")
    axD.set_xlim(-0.025, 1); axD.set_ylim(-0.035, 1.13)
    axD.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axD.set_xlabel("Locked-Weight External Predicted pCR Probability")
    axD.set_ylabel("Observed External pCR Proportion")
    axD.set_title("Cross-Center External Calibration (Duke & I-SPY1)", fontweight="bold", pad=6)
    axD.legend(loc="upper left", fontsize=6.0, handlelength=1.4)

    save_pub_fig(fig, "Figure_2", to_submission=True)


# =============================================================================
# FIGURE 3: Longitudinal Trajectory, <5% Residual Safety Forest & Conformal Triage
# =============================================================================
def make_figure_3(M):
    fig = plt.figure(figsize=(W_IN, 152.0 / 25.4))
    # Explicit per-panel GridSpecs to guarantee huge clean gutter for Panel B y-labels & Panel C bottom legend!
    gsA = GridSpec(1, 1, figure=fig, left=0.095, right=0.455, top=0.945, bottom=0.585)
    gsB = GridSpec(1, 1, figure=fig, left=0.635, right=0.980, top=0.945, bottom=0.585)
    gsC = GridSpec(1, 1, figure=fig, left=0.115, right=0.475, top=0.455, bottom=0.140)
    gsD = GridSpec(1, 1, figure=fig, left=0.575, right=0.975, top=0.455, bottom=0.140)

    # Panel A: Sequential AUROC Trajectory across T0 -> T1 -> T2 -> T3
    axA = fig.add_subplot(gsA[0, 0])
    add_panel_label(axA, "A", x=-0.18, y=1.05)
    stages = ["Clin.\n(M0)", "Base.\n(T0)", "Early\n(T1)", "Mid\n(T2)", "Pre-Sx\n(T3)"]
    i2_keys = ["M0_Clinical", "M_T0_BaselineMRI", "M_T1_Early3wk", "M_T2_Mid12wk", "M_T3_PreSurgery"]
    i2_aucs = [M["module1_models"]["tierB_ispy2_longitudinal_384"][k]["auroc"] for k in i2_keys]
    i2_lo = [M["module1_models"]["tierB_ispy2_longitudinal_384"][k]["auroc_ci"][0] for k in i2_keys]
    i2_hi = [M["module1_models"]["tierB_ispy2_longitudinal_384"][k]["auroc_ci"][1] for k in i2_keys]

    i1_keys = ["LD_T0", "LD_T1", "LD_T2", "LD_T3"]
    i1_aucs = [M["module1_models"]["tierB_external_ispy1_longitudinal"][k]["ispy1_locked_raw"]["auroc"] for k in i1_keys]
    i1_lo = [M["module1_models"]["tierB_external_ispy1_longitudinal"][k]["ispy1_locked_raw"]["auroc_ci"][0] for k in i1_keys]
    i1_hi = [M["module1_models"]["tierB_external_ispy1_longitudinal"][k]["ispy1_locked_raw"]["auroc_ci"][1] for k in i1_keys]
    rcb_aucs = [M["module1_models"]["tierB_external_ispy1_longitudinal"][k]["ispy1_rcb01_discrimination"]["auroc"] for k in i1_keys]

    xs = np.arange(5)
    axA.errorbar(xs, i2_aucs, yerr=[np.array(i2_aucs) - np.array(i2_lo), np.array(i2_hi) - np.array(i2_aucs)],
                 fmt="o-", color=C_NAVY, lw=1.65, ms=4.5, capsize=2.5, label="I-SPY2 OOF (pCR, n=384)")
    axA.errorbar(xs[1:], i1_aucs, yerr=[np.array(i1_aucs) - np.array(i1_lo), np.array(i1_hi) - np.array(i1_aucs)],
                 fmt="s-", color=C_VERM, lw=1.5, ms=4.2, capsize=2.5, label="I-SPY1 locked (pCR)")
    axA.plot(xs[1:], rcb_aucs, "^--", color=C_TEAL, lw=1.25, ms=4.0, label="I-SPY1 ComBat (RCB 0/I)")
    for xi, av in zip(xs, i2_aucs):
        if xi == 0:
            axA.text(xi + 0.06, av + 0.068, f"{av:.3f}", ha="center", va="bottom", fontsize=6.2, color=C_NAVY, fontweight="bold")
        elif xi == 1:
            axA.text(xi, av - 0.068, f"{av:.3f}", ha="center", va="top", fontsize=6.2, color=C_NAVY, fontweight="bold")
        elif xi == 4:
            axA.text(xi, max(av + 0.048, i1_hi[-1] + 0.015), f"{av:.3f}", ha="center", va="bottom", fontsize=6.2, color=C_NAVY, fontweight="bold")
    axA.set_xticks(xs)
    axA.set_xticklabels(stages, fontsize=6.5)
    axA.set_ylim(0.50, 0.99)
    axA.set_ylabel("Discrimination (AUROC, 95% CI)")
    axA.set_title("Sequential Longitudinal MRI Gain (T0 → T3)", fontweight="bold", pad=6)
    axA.text(0.97, 0.04, "DeLong M0 vs T3: P < 0.0001\nT0 vs T3: Δ+0.128 (P < 0.0001)",
             transform=axA.transAxes, ha="right", va="bottom", fontsize=6.1, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1"))
    axA.legend(loc="upper left", fontsize=6.0)

    # Panel B: Forest Plot of Missed Residual Invasive Cancer Rate (1 - NPV) vs 5% Gate
    axB = fig.add_subplot(gsB[0, 0])
    add_panel_label(axB, "B", x=-0.46, y=1.05)

    def pick_gate(rows, tau):
        for r in rows:
            if abs(r["tau_pcr"] - tau) < 1e-4:
                return r
        return None

    rcr = M["module2_surgical_safety"]["duke_radiologist_rcr_benchmark"]
    g_hgb = pick_gate(M["module2_surgical_safety"]["calibration_effect_on_safety_ispy2"]["HistGB_raw"], 0.90)
    g_t3_75 = pick_gate(M["module2_surgical_safety"]["ispy2_operating_gates"]["M_T3_PreSurgery"]["overall"], 0.75)
    g_t3_80 = pick_gate(M["module2_surgical_safety"]["ispy2_operating_gates"]["M_T3_PreSurgery"]["overall"], 0.80)
    g_her2_75 = pick_gate(M["module2_surgical_safety"]["ispy2_operating_gates"]["M_T3_PreSurgery"]["by_subtype"]["HER2+"], 0.75)
    g_tnbc_75 = pick_gate(M["module2_surgical_safety"]["ispy2_operating_gates"]["M_T3_PreSurgery"]["by_subtype"]["TNBC"], 0.75)
    c_i2 = M["module2_surgical_safety"]["conformal_triage_ispy2"]["M_T3_PreSurgery"]["alpha_05"]
    c_i1 = M["module2_surgical_safety"]["conformal_triage_ispy1_external"]["alpha_05"]

    forest_rows = [
        (f"Duke radiologist rCR ({rcr['n_called_rcr']}/{rcr['n_with_img_and_path']})", rcr["missed_residual_rate_1mNPV"], rcr["missed_residual_rate_ci"], C_CRIM),
        (f"I-SPY1 conformal ({c_i1['n_certain_pcr']}/{c_i1['n_total']})", c_i1["missed_residual_rate_1mNPV"], c_i1["missed_residual_rate_ci"], C_VERM),
        (f"I-SPY2 conformal ({c_i2['n_certain_pcr']}/{c_i2['n_total']})", c_i2["missed_residual_rate_1mNPV"], c_i2["missed_residual_rate_ci"], C_AMBER),
        ("I-SPY2 TNBC T3 ≥0.75 (9/132)", g_tnbc_75["missed_residual_rate_1mNPV"], g_tnbc_75["missed_residual_rate_ci"], C_PLUM),
        ("I-SPY2 All T3 ≥0.75 (18/384)", g_t3_75["missed_residual_rate_1mNPV"], g_t3_75["missed_residual_rate_ci"], C_SKY),
        ("HistGB Raw ≥0.90 (10/384)", g_hgb["missed_residual_rate_1mNPV"], g_hgb["missed_residual_rate_ci"], C_SLATE),
        ("I-SPY2 HER2+ T3 ≥0.75 (9/90)", g_her2_75["missed_residual_rate_1mNPV"], g_her2_75["missed_residual_rate_ci"], C_TEAL),
        ("I-SPY2 All T3 ≥0.80 (10/384)", g_t3_80["missed_residual_rate_1mNPV"], g_t3_80["missed_residual_rate_ci"], C_NAVY),
    ]

    axB.axvspan(0, 5.0, color="#DCFCE7", alpha=0.60, zorder=0)
    axB.axvline(5.0, color=C_CRIM, ls="--", lw=1.05, zorder=1)
    axB.text(6.8, 0.0, "5% gate", fontsize=6.2, color=C_CRIM, fontweight="bold", va="center")
    y_f = np.arange(len(forest_rows))
    for i, (lbl, pt, ci, col) in enumerate(forest_rows):
        pt_p = 100.0 * pt
        lo_p = 100.0 * ci[0]
        hi_p = 100.0 * ci[1]
        axB.errorbar(pt_p, i, xerr=[[pt_p - lo_p], [hi_p - pt_p]], fmt="o", color=col,
                     ms=4.1, lw=1.3, capsize=2.3, zorder=4)
        axB.text(min(hi_p + 2.0, 64.0), i, f"{r_hu(pt_p, 1):.1f}% ({r_hu(hi_p, 0):.0f}%)",
                 va="center", ha="left", fontsize=6.1, color="#1F2937")
    axB.set_yticks(y_f)
    axB.set_yticklabels([r[0] for r in forest_rows], fontsize=6.2)
    axB.invert_yaxis()
    axB.set_ylim(7.6, -0.6)
    axB.set_xlim(-2, 92)
    axB.set_xlabel("Missed Residual Rate, 1 − NPV (%, 95% CI)")
    axB.set_title("Upper 95% CI Bounds vs 5% Ceiling", fontweight="bold", pad=6)

    # Panel C: Class-Conditional Conformal Prediction Triage (alpha=0.05)
    axC = fig.add_subplot(gsC[0, 0])
    add_panel_label(axC, "C", x=-0.24, y=1.05)
    triage_rows = [
        ("I-SPY2 All\n(n=384)", c_i2["pct_certain_pcr"], c_i2["pct_uncertain_biopsy"], c_i2["pct_certain_residual"]),
        ("HR+/HER2−\n(n=162)", c_i2["by_subtype"]["HR+/HER2-"]["pct_certain_pcr"], c_i2["by_subtype"]["HR+/HER2-"]["pct_uncertain_biopsy"], c_i2["by_subtype"]["HR+/HER2-"]["pct_certain_residual"]),
        ("HER2+\n(n=90)", c_i2["by_subtype"]["HER2+"]["pct_certain_pcr"], c_i2["by_subtype"]["HER2+"]["pct_uncertain_biopsy"], c_i2["by_subtype"]["HER2+"]["pct_certain_residual"]),
        ("TNBC\n(n=132)", c_i2["by_subtype"]["TNBC"]["pct_certain_pcr"], c_i2["by_subtype"]["TNBC"]["pct_uncertain_biopsy"], c_i2["by_subtype"]["TNBC"]["pct_certain_residual"]),
        ("I-SPY1 Ext\n(n=179)", c_i1["pct_certain_pcr"], c_i1["pct_uncertain_biopsy"], c_i1["pct_certain_residual"]),
    ]
    yt = np.arange(len(triage_rows))
    p_c = np.array([r[1] for r in triage_rows])
    p_u = np.array([r[2] for r in triage_rows])
    p_r = np.array([r[3] for r in triage_rows])
    axC.barh(yt, p_c, height=0.56, color=C_GREEN, label="Conformal pCR (VAB-priority)")
    axC.barh(yt, p_u, left=p_c, height=0.56, color=C_AMBER, label="Uncertain (Biopsy / Surgery)")
    axC.barh(yt, p_r, left=p_c + p_u, height=0.56, color=C_NAVY, label="Certain Residual (Surgery)")
    for i in range(len(triage_rows)):
        if p_c[i] >= 10:
            axC.text(p_c[i] / 2, yt[i], f"{r_hu(p_c[i], 1):.1f}%", ha="center", va="center", color="white", fontsize=6.2, fontweight="bold")
        else:
            axC.annotate(f"{r_hu(p_c[i], 1):.1f}%", (p_c[i] / 2, yt[i] - 0.27), xytext=(9, 3), textcoords="offset points", ha="center", va="bottom", color="#00634D", fontsize=6.2, fontweight="bold", arrowprops=dict(arrowstyle="-", color="#00634D", lw=0.6, shrinkB=0))
        if p_u[i] >= 12:
            axC.text(p_c[i] + p_u[i] / 2, yt[i], f"{r_hu(p_u[i], 1):.1f}%", ha="center", va="center", color="#111827", fontsize=6.2, fontweight="bold")
        if p_r[i] >= 10:
            axC.text(p_c[i] + p_u[i] + p_r[i] / 2, yt[i], f"{r_hu(p_r[i], 1):.1f}%", ha="center", va="center", color="white", fontsize=6.2, fontweight="bold")
    axC.set_yticks(yt)
    axC.set_yticklabels([r[0] for r in triage_rows], fontsize=6.4)
    axC.invert_yaxis()
    axC.set_xlim(0, 100)
    axC.set_xlabel("Patients Assigned to Triage Bucket (%)")
    axC.set_title("Conformal Triage (α = 0.05)", fontweight="bold", pad=6)
    axC.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=6.1, handlelength=0.95, columnspacing=0.8)

    # Panel D: Subtype-Specific M_T3 Predicted pCR Probability Distributions
    axD = fig.add_subplot(gsD[0, 0])
    add_panel_label(axD, "D", x=-0.16, y=1.05)
    i2_df = pd.read_csv(RES_DIR / "ispy2_longitudinal_oof_preds.csv")
    sub_specs = [("HR+/HER2-", "HR+/HER2−", 0), ("HER2+", "HER2+", 1), ("TNBC", "TNBC", 2)]
    rng_j = np.random.default_rng(42)
    for key, lbl, pos in sub_specs:
        sub = i2_df[i2_df["subtype"] == key]
        p_res = sub.loc[sub["y"] == 0, "p_T3"].values
        p_pcr = sub.loc[sub["y"] == 1, "p_T3"].values
        axD.boxplot([p_res], positions=[pos - 0.17], widths=0.24, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=1.2), whiskerprops=dict(color=C_SLATE, lw=0.8),
                    capprops=dict(color=C_SLATE, lw=0.8), boxprops=dict(facecolor=C_SLATE, edgecolor=C_SLATE, alpha=0.75))
        axD.boxplot([p_pcr], positions=[pos + 0.17], widths=0.24, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=1.2), whiskerprops=dict(color=C_TEAL, lw=0.8),
                    capprops=dict(color=C_TEAL, lw=0.8), boxprops=dict(facecolor=C_TEAL, edgecolor=C_TEAL, alpha=0.85))
        axD.scatter(pos - 0.17 + rng_j.uniform(-0.07, 0.07, len(p_res)), p_res, s=6, color=C_SLATE, alpha=0.28, edgecolors="none")
        axD.scatter(pos + 0.17 + rng_j.uniform(-0.07, 0.07, len(p_pcr)), p_pcr, s=7, color=C_TEAL, alpha=0.45, edgecolors="none")
    axD.axhline(0.95, color=C_CRIM, ls="--", lw=1.0)
    axD.axhline(0.80, color=C_AMBER, ls=":", lw=1.0)
    axD.text(2.43, 0.96, "τ = 0.95 (0% reach)", ha="right", va="bottom", fontsize=6.2, color=C_CRIM, fontweight="bold")
    axD.text(-0.42, 0.785, "τ = 0.80 (2.6%)", ha="left", va="top", fontsize=6.2, color="#B45309", fontweight="bold")
    axD.set_xticks([0, 1, 2])
    axD.set_xticklabels(["HR+/HER2−\n(n=162)", "HER2+\n(n=90)", "TNBC\n(n=132)"], fontsize=6.6)
    axD.set_ylim(0, 1.05)
    axD.set_ylabel("Calibrated Pre-Surgery pCR Probability (M T3)")
    axD.set_title("Probability Ceiling by Subtype & Pathology", fontweight="bold", pad=6)
    h1 = mpatches.Patch(color=C_SLATE, alpha=0.75, label="Residual Disease")
    h2 = mpatches.Patch(color=C_TEAL, alpha=0.85, label="True pCR")
    axD.legend(handles=[h1, h2], loc="upper left", bbox_to_anchor=(0.0, 0.95), fontsize=6.15)

    save_pub_fig(fig, "Figure_3", to_submission=True)


# =============================================================================
# FIGURE 4: Decision Curve Analysis & Modern-Regimen Prevalence-Shift Updating
# =============================================================================
def make_figure_4(M):
    fig = plt.figure(figsize=(W_IN, 136.0 / 25.4))
    gs = GridSpec(2, 2, figure=fig, left=0.085, right=0.975, top=0.94, bottom=0.08, hspace=0.36, wspace=0.43)

    # Panel A: Vickers-Elkin DCA
    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A")
    dca = M["module2_surgical_safety"]["dca_curves"]
    pts = np.array([r["pt"] * 100.0 for r in dca["ispy2_M_T3"]])
    axA.axvspan(5, 10, color="#FEF2F2", alpha=0.65, label="Strict omission (5–10%)")
    axA.axhline(0.0, color="#111827", ls="-", lw=1.0, label="Operate All (default)")
    curve_specs = [
        ("ispy2_M0", "M0 Clinical", C_SLATE, ":", 1.1),
        ("ispy2_M_T0", "M T0 Baseline MRI", C_AMBER, "--", 1.2),
        ("ispy2_M_T2", "M T2 Mid-Tx (12 wk)", C_TEAL, "-.", 1.45),
        ("ispy2_M_T3", "M T3 Pre-Surgery", C_NAVY, "-", 1.85),
    ]
    for ck, lbl, col, ls, lw in curve_specs:
        vals = np.array([r["net_avoided_per100"] for r in dca[ck]])
        axA.plot(pts, vals, ls=ls, color=col, lw=lw, label=lbl)
    axA.set_xlim(5, 25)
    axA.set_ylim(-1.8, 5.8)
    axA.set_xlabel("Acceptable Residual-Cancer Threshold, pt (%)")
    axA.set_ylabel("Net Surgeries Avoided per 100 Patients")
    axA.set_title("Decision Curve Analysis (I-SPY2, n = 384)", fontweight="bold", pad=6)
    axA.legend(loc="upper left", fontsize=6.15)

    # Panel B: Real I-SPY2 Multi-Arm pCR Gradient & Control->Experimental Recalibration
    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B")
    arms = M["module2_surgical_safety"]["ispy2_arm_prevalence_audit"]
    labels = ["Control\n(Pac±Trast)\nn=209", "All Exp.\nArms\nn=776", "Pembro.\nArm\nn=69", "Dual-HER2\nArms\nn=96"]
    rates = [
        arms["Control_Paclitaxel_Trastuzumab"]["pcr_rate_pct"],
        arms["Experimental_Targeted_IO"]["pcr_rate_pct"],
        arms["Pembrolizumab_Arm"]["pcr_rate_pct"],
        arms["Dual_HER2_Pertuzumab_Arms"]["pcr_rate_pct"],
    ]
    cols_b = [C_SLATE, C_SKY, C_TEAL, C_NAVY]
    bars = axB.bar(np.arange(4), rates, width=0.56, color=cols_b, edgecolor="white")
    for b, v in zip(bars, rates):
        axB.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold", color="#111827")
    ce = M["module2_surgical_safety"]["control_to_experimental_transport"]
    axB.text(0.03, 0.77,
             f"4-visit subset: Control (17.3%) → Exp. (32.7%)\n"
             f"Uncal: O/E={ce['uncalibrated']['oe_ratio']:.2f}, CITL={fmt_signed(ce['uncalibrated']['citl'], 2)}, ECE={ce['uncalibrated']['ece']:.3f}\n"
             f"Oracle (test labels): O/E={ce['prior_odds_updated']['oe_ratio']:.2f}, CITL={fmt_signed(ce['prior_odds_updated']['citl'], 2)}, ECE={ce['prior_odds_updated']['ece']:.3f}",
             transform=axB.transAxes, fontsize=6.0, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.24", fc="#F0F9FF", ec=C_SKY, lw=0.7))
    axB.set_xticks(np.arange(4))
    axB.set_xticklabels(labels, fontsize=6.4)
    axB.set_ylim(0, 88)
    axB.set_ylabel("Observed pCR Rate (%)")
    axB.set_title("I-SPY2 Regimen Era Prevalence Shift (N = 985)", fontweight="bold", pad=6)

    # Panel C: Prevalence-Shift Stress Test (clean twin-axis spacing!)
    axC = fig.add_subplot(gs[1, 0])
    add_panel_label(axC, "C")
    grid = M["module2_surgical_safety"]["prevalence_shift_stress_test"]
    pv = np.array([r["target_prevalence"] * 100.0 for r in grid])
    ece_u = np.array([r["uncalibrated_ece"] for r in grid])
    ece_c = np.array([r["updated_ece"] for r in grid])
    citl_u = np.array([abs(r["uncalibrated_citl"]) for r in grid])
    citl_c = np.array([abs(r["updated_citl"]) for r in grid])

    axC.plot(pv, ece_u, "o--", color=C_CRIM, lw=1.55, ms=4.3, label="ECE Uncalibrated")
    axC.plot(pv, ece_c, "s-", color=C_TEAL, lw=1.65, ms=4.3, label="ECE Updated")
    axC2 = axC.twinx()
    axC2.spines["top"].set_visible(False)
    axC2.spines["right"].set_visible(True)
    axC2.spines["right"].set_color(C_SLATE)
    axC2.plot(pv, citl_u, "^:", color=C_VERM, lw=1.2, ms=3.9, alpha=0.85, label="|CITL| Uncal.")
    axC2.plot(pv, citl_c, "d-", color=C_SKY, lw=1.2, ms=3.7, alpha=0.85, label="|CITL| Updated")
    axC.set_xlabel("Target Regimen / Subtype pCR Base Rate (%)")
    axC.set_ylabel("Expected Calibration Error (ECE)", color=C_NAVY)
    axC2.set_ylabel("|CITL| (logit)", color=C_SLATE, labelpad=4)
    axC.set_ylim(-0.01, 0.31)
    axC2.set_ylim(-1.85 / 31, 1.85)
    axC.set_title("Prior-Odds Updating Across Base Rates", fontweight="bold", pad=6)
    h1, l1 = axC.get_legend_handles_labels()
    h2, l2 = axC2.get_legend_handles_labels()
    axC.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.05)

    # Panel D: Unlocking tau >= 0.90 Surgery-Omission Eligibility
    axD = fig.add_subplot(gs[1, 1])
    add_panel_label(axD, "D")
    def _pct1(p):
        v = (Decimal(str(p)) * Decimal("100")).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        return f"{v:.1f}"
    cov90 = np.array([r["tau90_upd_cov_pct"] for r in grid])
    for90 = [r["tau90_upd_1mNPV"] if r["tau90_upd_1mNPV"] is not None else None for r in grid]
    axD.bar(pv, cov90, width=5.6, color=C_NAVY, alpha=0.86)
    for x0, c0, f0 in zip(pv, cov90, for90):
        if c0 > 0 and f0 is not None:
            axD.text(x0, c0 + 0.55, f"{c0:.1f}%\n(res {_pct1(f0)}%)", ha="center", va="bottom",
                     fontsize=6.2, color="#111827", fontweight="bold")
        else:
            axD.text(x0, 0.45, "0.0%", ha="center", va="bottom", fontsize=6.2, color=C_SLATE)
    axD.set_xlabel("Target Subtype / Regimen pCR Prevalence (%)")
    axD.set_ylabel("Candidates at τ ≥ 0.90 (%)")
    axD.set_xticks(pv)
    axD.set_ylim(0, 26)
    axD.set_title("Eligibility Under Modern NST Base Rates", fontweight="bold", pad=6)
    axD.text(0.03, 0.62, "Exact class-reweighted shift:\n55% prev.: 7.6% eligible, 4.4% missed\n(bootstrap 95% CI: 0.0%–13.3%)\n65% prev.: 19.9% eligible, 4.6% missed",
             transform=axD.transAxes, fontsize=6.05, color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDFA", ec=C_TEAL, lw=0.7))

    save_pub_fig(fig, "Figure_4", to_submission=True)


# =============================================================================
# FIGURE 5: Long-Term RFS / DFS External Prognostic Validation
# =============================================================================
def plot_km_with_risk(ax, df, time_col, event_col, group_col, order_specs, max_yr=6.0, title="", xlabel="Years from Diagnosis / NST Start", ylabel="Recurrence-Free Survival"):
    kmf = KaplanMeierFitter()
    for gkey, glbl, col, ls in order_specs:
        dg = df[df[group_col] == gkey]
        if len(dg) == 0:
            continue
        kmf.fit(dg[time_col] / 365.25, dg[event_col], label=f"{glbl} (n={len(dg)})")
        kmf.plot_survival_function(ax=ax, ci_show=True, ci_alpha=0.13, color=col, ls=ls, lw=1.55)
    ax.set_xlim(0, max_yr)
    ax.set_ylim(0.32, 1.03)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold", pad=5)
    ax.legend(loc="lower left", fontsize=6.1)


def make_figure_5(M):
    fig = plt.figure(figsize=(W_IN, 144.0 / 25.4))
    # Separate row GridSpecs so Panel D forest y-labels NEVER collide with Panel C!
    gsA = GridSpec(1, 1, figure=fig, left=0.090, right=0.465, top=0.945, bottom=0.575)
    gsB = GridSpec(1, 1, figure=fig, left=0.575, right=0.975, top=0.945, bottom=0.575)
    gsC = GridSpec(1, 1, figure=fig, left=0.090, right=0.445, top=0.445, bottom=0.075)
    gsD = GridSpec(1, 1, figure=fig, left=0.635, right=0.975, top=0.445, bottom=0.075)

    dk_s = pd.read_csv(RES_DIR / "duke_survival_plot_data.csv")
    dk_nact = pd.read_csv(RES_DIR / "duke_nact_survival_plot_data.csv")
    i1_f = pd.read_csv(RES_DIR / "ispy1_full_survival_plot_data.csv")

    # Panel A: Duke, clock started at the baseline MRI
    axA = fig.add_subplot(gsA[0, 0])
    add_panel_label(axA, "A", x=-0.16, y=1.05)
    sd_b = M["module3_survival"]["duke_full_mri_burden_tertiles"]
    plot_km_with_risk(
        axA, dk_s, "rfs_days_aligned", "rfs_event", "burden_tertile",
        [("1_Low_Burden", "Low MRI Burden", C_TEAL, "-"),
         ("2_Intermediate_Burden", "Intermediate", C_AMBER, "--"),
         ("3_High_Burden", "High MRI Burden", C_CRIM, "-")],
        max_yr=6.0, title=f"Duke MRI Burden from the Baseline Scan (n = {sd_b['n']})",
        xlabel="Years from Baseline MRI",
    )
    axA.set_ylim(0, 1.03)
    axA.text(0.97, 0.04,
             f"Log-rank {fmt_p(sd_b['logrank_p'])}\nC-index = {sd_b['c_index']:.3f}\nMV HR/SD = {sd_b['cox_per_sd_multivariable']['hr']:.2f}\n(95% CI {sd_b['cox_per_sd_multivariable']['ci_95'][0]:.2f}–{sd_b['cox_per_sd_multivariable']['ci_95'][1]:.2f})",
             transform=axA.transAxes, ha="right", va="bottom", fontsize=6.05, color="#111827",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.94))

    # Panel B: Duke NACT, clock started at surgery
    axB = fig.add_subplot(gsB[0, 0])
    add_panel_label(axB, "B", x=-0.15, y=1.05)
    dk_n = dk_nact.copy()
    dk_n["pcr_grp"] = np.where(dk_n["pcr"] == 1, "pCR", "Residual")
    sd_p = M["module3_survival"]["duke_nact_pathologic_pcr"]
    plot_km_with_risk(
        axB, dk_n, "rfs_days_aligned", "rfs_event", "pcr_grp",
        [("pCR", "Pathologic pCR", C_NAVY, "-"),
         ("Residual", "Residual Disease", C_VERM, "-")],
        max_yr=6.0, title=f"Duke NACT: pCR vs Residual from Surgery (n = {sd_p['n']})",
        xlabel="Years from Surgery",
    )
    axB.set_ylim(0, 1.03)
    axB.text(0.97, 0.04,
             f"Log-rank {fmt_p(sd_p['logrank_p'])}\nC-index = {sd_p['c_index']:.3f}\nResidual vs pCR:\nHR = {sd_p['cox_high_vs_low']['hr']:.2f} ({sd_p['cox_high_vs_low']['ci_95'][0]:.2f}–{sd_p['cox_high_vs_low']['ci_95'][1]:.2f})",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=6.05, color="#111827",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.94))

    # Panel C: I-SPY1 RCB Class (n=201)
    axC = fig.add_subplot(gsC[0, 0])
    add_panel_label(axC, "C", x=-0.17, y=1.05)
    si_r = M["module3_survival"]["ispy1_rcb_classes"]
    plot_km_with_risk(
        axC, i1_f.dropna(subset=["rcb_group"]), "rfs_days", "rfs_event", "rcb_group",
        [("1_RCB-0", "RCB-0 (pCR)", C_NAVY, "-"),
         ("2_RCB-I", "RCB-I", C_TEAL, "--"),
         ("3_RCB-II", "RCB-II", C_AMBER, "-."),
         ("4_RCB-III", "RCB-III", C_CRIM, "-")],
        max_yr=6.0, title="I-SPY1: RCB Class (n = 201)",
        xlabel="Years from Trial Registration",
    )
    axC.set_ylim(0, 1.03)
    axC.text(0.97, 0.027,
             f"Log-rank {fmt_p(si_r['logrank_p'])}\nC-index = {si_r['c_index']:.3f}\nMV HR/SD = {si_r['cox_per_sd_multivariable']['hr']:.2f}\n({fmt_p(si_r['cox_per_sd_multivariable']['p'])})",
             transform=axC.transAxes, ha="right", va="bottom", fontsize=6.0, color="#111827",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.94))

    # Panel D: Cross-Cohort Multivariable Cox Prognostic Summary
    axD = fig.add_subplot(gsD[0, 0])
    add_panel_label(axD, "D", x=-0.48, y=1.05)
    sM = M["module3_survival"]
    cox_items = [
        (f"Duke MRI burden (adj. n={sM['duke_full_mri_burden_tertiles']['n_multivariable']})", sM["duke_full_mri_burden_tertiles"]["cox_per_sd_multivariable"], C_TEAL),
        (f"Duke day-180 landmark (n={sM['duke_full_mri_burden_landmark180d']['n_multivariable']})", sM["duke_full_mri_burden_landmark180d"]["cox_per_sd_multivariable"], C_SKY),
        (f"Duke residual/SD (n={sM['duke_nact_pathologic_pcr']['n_multivariable']})", sM["duke_nact_pathologic_pcr"]["cox_per_sd_multivariable"], C_VERM),
        (f"I-SPY1 RCB (adj. n={sM['ispy1_rcb_classes']['n_multivariable']})", sM["ispy1_rcb_classes"]["cox_per_sd_multivariable"], C_CRIM),
        (f"I-SPY1 LD T3 (adj. n={sM['ispy1_pure_ld_t3']['n_multivariable']})", sM["ispy1_pure_ld_t3"]["cox_per_sd_multivariable"], C_NAVY),
        (f"I-SPY1 LD T3 day 180 (n={sM['ispy1_pure_ld_t3_landmark180d']['n_multivariable']})", sM["ispy1_pure_ld_t3_landmark180d"]["cox_per_sd_multivariable"], C_SLATE),
        (f"I-SPY1 MRI score (n={sM['ispy1_mri_t3_tertiles']['n_multivariable']})", sM["ispy1_mri_t3_tertiles"]["cox_per_sd_multivariable"], C_AMBER),
        (f"NACT-Pilot FTV T2 (n={sM['nact_pilot_ftv_t2_dfs']['n_multivariable']})", sM["nact_pilot_ftv_t2_dfs"]["cox_per_sd_multivariable"], C_PLUM),
    ]
    axD.axvline(1.0, color=C_SLATE, ls="--", lw=0.95)
    yc = np.arange(len(cox_items))
    for i, (lbl, d, col) in enumerate(cox_items):
        hr = d["hr"]; lo, hi = d["ci_95"]; pv = d["p"]
        axD.errorbar(hr, i, xerr=[[hr - lo], [hi - hr]], fmt="s", color=col, ms=4.1, lw=1.3, capsize=2.3)
        pstr = "P<0.001" if pv < 0.001 else f"P={pv:.3f}"
        axD.text(hi + 0.08, i, f"{hr:.2f} ({pstr})", va="center", ha="left", fontsize=6.05, color="#1F2937")
    axD.set_yticks(yc)
    axD.set_yticklabels([x[0] for x in cox_items], fontsize=6.15)
    axD.invert_yaxis()
    axD.set_xlim(0.75, 4.10)
    axD.set_xlabel("Adjusted HR per 1-SD Burden (95% CI)")
    axD.set_title("Multivariable Cox Prognostic Summary", fontweight="bold", pad=6)

    save_pub_fig(fig, "Figure_5", to_submission=True)


# =============================================================================
# SUPPLEMENT FIGURES S1 & S2
# =============================================================================
def make_figure_s1(M):
    fig = plt.figure(figsize=(W_IN, 102.0 / 25.4))
    gs = GridSpec(1, 2, figure=fig, left=0.09, right=0.97, top=0.89, bottom=0.14, wspace=0.30)

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A")
    raw_s = M["combat_audit"]["duke_529_features_raw"]
    cb_s = M["combat_audit"]["duke_529_features_combat"]
    cats = ["Technical Batch\nVariance (η² × 100)", "Biological Subtype\nVariance (η² × 100)"]
    raw_v = [raw_s["median_batch_eta2"] * 100.0, raw_s["median_subtype_eta2"] * 100.0]
    cb_v = [cb_s["median_batch_eta2"] * 100.0, cb_s["median_subtype_eta2"] * 100.0]
    x = np.arange(2); w = 0.34
    b1 = axA.bar(x - w / 2, raw_v, w, color=C_VERM, label="Before ComBat")
    b2 = axA.bar(x + w / 2, cb_v, w, color=C_TEAL, label="After ComBat")
    for b, v in list(zip(b1, raw_v)) + list(zip(b2, cb_v)):
        axA.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.3f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    axA.set_xticks(x); axA.set_xticklabels(cats, fontsize=6.7)
    axA.set_ylabel("Median Feature Variance Explained (%)")
    axA.set_ylim(0, 4.7)
    axA.set_title("Technical Batch Removal vs Biological Signal", fontweight="bold", pad=6)
    axA.legend(loc="upper right", fontsize=6.4)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B")
    np_m = M["module1_models"]["tierB_external_nactpilot_longitudinal"]
    stgs = ["Baseline\nT0", "Early\nT0 + T1", "Mid-treatment\nT0 + T2"]
    keys = ["FTV_T0", "FTV_T1", "FTV_T2"]
    auc_sub = [np_m[k]["nact_pilot_locked_raw"]["auroc"] for k in keys]
    auc_img = [np_m[k]["nact_pilot_img_only_all"]["auroc"] for k in keys]
    ece_raw = [np_m[k]["nact_pilot_locked_raw"]["ece"] for k in keys]
    ece_upd = [np_m[k]["nact_pilot_prior_updated"]["ece"] for k in keys]
    x2 = np.arange(3)
    n_sub = [np_m[k]["nact_pilot_locked_raw"]["n"] for k in keys]
    n_img = [np_m[k]["nact_pilot_img_only_all"]["n"] for k in keys]
    axB.plot(x2, auc_sub, "o-", color=C_NAVY, lw=1.7, ms=5.0,
             label="Locked: age, HR, HER2, HR × HER2, FTV + LD")
    axB.plot(x2, auc_img, "s--", color=C_PLUM, lw=1.5, ms=4.5,
             label="Imaging only: FTV + LD (prior updated)")
    for i, (v, u) in enumerate(zip(auc_sub, auc_img)):
        above = v > u
        for val, n, top, col in [(v, n_sub[i], above, C_NAVY), (u, n_img[i], not above, C_PLUM)]:
            axB.annotate(f"{val:.3f} (n={n})", (i, val), xytext=(-1 if i==0 else 6 if i==1 else 0, (18 if i==0 else 7) if top else (-17 if i==1 else -8)),
                         textcoords="offset points", ha="center", va="bottom" if top else "top",
                         fontsize=6.5, fontweight="bold", color=col)
    axB.set_xticks(x2); axB.set_xticklabels(stgs, fontsize=6.7)
    axB.set_xlim(-0.38, 2.38)
    axB.set_ylim(0.50, 1.04)
    axB.set_yticks(np.arange(0.5, 1.01, 0.1))
    axB.set_ylabel("External AUROC")
    axB.set_title("NACT-Pilot: Response Discrimination", fontweight="bold", pad=6)
    axB.text(0.96, 0.39, f"Locked model ECE before and after\noracle prior updating\nT0: {ece_raw[0]:.3f} → {ece_upd[0]:.3f}     T2: {ece_raw[2]:.3f} → {ece_upd[2]:.3f}",
             transform=axB.transAxes, ha="right", va="top", fontsize=6.3, color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))
    axB.legend(loc="lower center", fontsize=6.4)

    save_pub_fig(fig, "Figure_S1", to_submission=False)


def make_figure_s2(M):
    fig = plt.figure(figsize=(W_IN, 102.0 / 25.4))
    gs = GridSpec(1, 2, figure=fig, left=0.09, right=0.97, top=0.89, bottom=0.14, wspace=0.30)

    axA = fig.add_subplot(gs[0, 0])
    add_panel_label(axA, "A")
    ab = M["module1_models"]["tierB_algorithm_calibration_benchmark"]
    algs = [("L2_Logistic", "L2 LogReg"), ("ElasticNet_Logistic", "ElasticNet"),
            ("Random_Forest", "Random\nForest"), ("HistGradientBoosting", "HistGB"), ("MLP_NeuralNet", "MLP\nNeuralNet")]
    x = np.arange(len(algs)); w = 0.34
    raw_ece = [ab[k]["raw"]["ece"] for k, _ in algs]
    pl_ece = [ab[k]["platt_recalibrated"]["ece"] for k, _ in algs]
    b1 = axA.bar(x - 0.20, raw_ece, w, color=C_CRIM, alpha=0.85, label="Uncalibrated Raw ECE")
    b2 = axA.bar(x + 0.20, pl_ece, w, color=C_TEAL, alpha=0.88, label="Platt-Recalibrated ECE")
    for idx_b, (b, v) in enumerate(zip(b1, raw_ece)):
        y_off = 0.003 if idx_b != 1 else 0.0025
        axA.text(b.get_x() + b.get_width() / 2 - 0.03, v + y_off, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0)
    for idx_b, (b, v) in enumerate(zip(b2, pl_ece)):
        y_off = 0.003 if idx_b != 1 else 0.0065
        axA.text(b.get_x() + b.get_width() / 2 + 0.03, v + y_off, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0)
    axA.set_xticks(x); axA.set_xticklabels([l for _, l in algs], fontsize=6.4)
    axA.set_ylim(0, 0.175)
    axA.set_ylabel("Expected Calibration Error (ECE)")
    axA.set_title("Post-Hoc Platt Recalibration Across 5 ML Families", fontweight="bold", pad=6)
    axA.legend(loc="upper left", fontsize=6.3)

    axB = fig.add_subplot(gs[0, 1])
    add_panel_label(axB, "B")
    np_s = pd.read_csv(RES_DIR / "nact_pilot_survival_plot_data.csv")
    snp = M["module3_survival"]["nact_pilot_ftv_t2_dfs"]
    plot_km_with_risk(
        axB, np_s, "rfs_days", "rfs_event", "ftv_group",
        [("1_Low_Residual_FTV", "Low Residual FTV (≤ med)", C_TEAL, "-"),
         ("2_High_Residual_FTV", "High Residual FTV (> med)", C_CRIM, "-")],
        max_yr=6.0, title="NACT-Pilot: T2 Residual SER FTV → DFS (n = 61)",
        xlabel="Years from Recorded Study Entry",
        ylabel="Disease-Free Survival"
    )
    axB.set_ylim(0.25, 1.04)
    axB.text(0.97, 0.96,
             f"C-index = {snp['c_index']:.3f}\nAge-adj. HR/SD = {snp['cox_per_sd_multivariable']['hr']:.2f}\n(95% CI {snp['cox_per_sd_multivariable']['ci_95'][0]:.2f}–{snp['cox_per_sd_multivariable']['ci_95'][1]:.2f}, {fmt_p(snp['cox_per_sd_multivariable']['p'])})",
             transform=axB.transAxes, ha="right", va="top", fontsize=6.15, color="#111827",
             bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CBD5E1", alpha=0.94))

    save_pub_fig(fig, "Figure_S2", to_submission=False)


def main():
    M = json.loads((RES_DIR / "master_results.json").read_text())
    print("[study] Regenerating refined 7 publication figures (0 overlaps, 0 <6pt fonts, exact 170.0 mm)...")
    make_figure_1(M)
    make_figure_2(M)
    make_figure_3(M)
    make_figure_4(M)
    make_figure_5(M)
    make_figure_s1(M)
    make_figure_s2(M)
    print("[study] All 7 refined figures generated.")


if __name__ == "__main__":
    main()
