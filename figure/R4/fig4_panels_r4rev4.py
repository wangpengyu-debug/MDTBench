#!/usr/bin/env python3
"""MDTBench Figure 4 — standalone panels, v6 geometry.

Renders the three panels of the v6 composite (fig4_assemble_r4rev6.py) as
individual files, each at the manuscript text-block width (169.90 mm =
6.689 in) and at exactly the height its band occupies in the composite, so
panel proportions, font sizes and marker sizes are identical in both:

  Fig4a_progression_specialist   rainclouds + specialist ranges (shared names)
  Fig4b_quality_reference_profile combined quality + reference profile
  Fig4c_failure_heatmap           failure-mode heatmap

All v6 fixes are included: compact headers hugging the plots, raised panel
letters in b and c, haloed raincloud markers in a clean inner lane, separated
Improved (%) pairs, lane-based collision-safe specialist labels, and x-axis
titles positioned from the measured tick depth.

Outputs SVG / PDF / 600-dpi PNG per panel. Letters are drawn by default;
set ADD_LETTERS = False for letter-free panels (composite bakes its own).

Portable paths as the assembly: data auto-detected next to this script;
override with R4_DATA / R4_OUT / R4_TURN_SCORES. Falls back to
R4_paired_progression_detail.csv (composite-score deltas, with a warning)
when the server-side R1-R6 turn_level_scores.csv is not reachable.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
import numpy as np
import os
import pandas as pd
from pathlib import Path

ADD_LETTERS = True

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get(
    "R4_DATA", BASE / "results_intersection_285_qwen37plus"))
OUT = Path(os.environ.get("R4_OUT", BASE / "figures_fig4_v3"))
if not DATA.is_dir():
    raise SystemExit(
        f"Data directory not found: {DATA}\n"
        "Run this script from the R4 plot directory, or set R4_DATA.")
OUT.mkdir(parents=True, exist_ok=True)

INK, GREY, LGREY, ZEBRA = "#262626", "#777777", "#E3E3E3", "#F2F2F2"
FAMILY = {"Closed-source general": "#0072B2",
          "Open-source general":  "#E69F00",
          "Medical LVLM":         "#CC79A7"}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 7.0, "axes.linewidth": 0.8,
    "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
})

# ------------------------------------------------------------------ data
prim = pd.read_csv(DATA / "R4_model_primary_summary.csv").query("analysis_set=='common_turn'")
prim = prim.sort_values("mean_role_score", ascending=False).reset_index(drop=True)
ORDER = prim.model.tolist(); N = len(ORDER)
DISP = dict(zip(prim.model, prim.display_name))
FAM = dict(zip(prim.model, prim.model_family))
Q1 = dict(zip(prim.model, prim.q1)); MED = dict(zip(prim.model, prim["median"]))
Q3 = dict(zip(prim.model, prim.q3))
MEAN = dict(zip(prim.model, prim.mean_role_score))
CI = {m: (r.ci95_low, r.ci95_high) for m, r in prim.set_index("model").iterrows()}

rr = pd.read_csv(DATA / "R4_role_reference_model_summary.csv").query("analysis_set=='common_turn'")
REF = dict(zip(rr.model, rr.mean_reference_content_score))

fail = pd.read_csv(DATA / "R4_failure_mode_eligible_rates.csv").query("analysis_set=='common_turn'")
FR = fail.pivot(index="model", columns="failure_id", values="violations_per_100_eligible_turns")
FNAME = dict(zip(fail.failure_id, fail.failure_name))
FIDS = ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"]

spec = pd.read_csv(DATA / "R4_specialty_summary.csv").query("analysis_set=='common_turn'")
imb = pd.read_csv(DATA / "R4_specialty_imbalance_by_model.csv").set_index("display_name")
ABBR = {"Nuclear Medicine": "Nuclear med.", "Internal Medicine": "Internal med.",
        "Infectious Diseases": "Infectious dis.", "Medical Oncology": "Medical onc."}

fam_c = lambda m: FAMILY[FAM[m]]

def tint(hexcol, a):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return (r / 255 * a + (1 - a), g / 255 * a + (1 - a), b / 255 * a + (1 - a))

def strip_axes(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

def measure(ax, s, fs):
    t = ax.text(0, 0, s, fontsize=fs)
    ax.figure.canvas.draw()
    bb = t.get_window_extent()
    w = ax.transData.inverted().transform([(bb.x0, 0), (bb.x1, 0)])
    t.remove()
    return w[1, 0] - w[0, 0]

def model_rows(ax, fs, labels=True):
    ax.set_yticks(np.arange(N))
    if labels:
        ax.set_yticklabels([DISP[m] for m in ORDER], fontsize=fs)
        for tick, m in zip(ax.get_yticklabels(), ORDER):
            tick.set_color(fam_c(m))
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, pad=2)

def xlabel_below(ax, text, xfrac, fs, tickfs):
    """Bold x-axis title placed from the measured tick depth so it can
    never overlap the tick labels."""
    axh_in = ax.get_position().height * ax.figure.get_size_inches()[1]
    y = -(3.5 + 1.32 * tickfs + 3.2) / (axh_in * 72.0)
    ax.set_xlabel(text, fontsize=fs, fontweight="bold")
    ax.xaxis.set_label_coords(xfrac, y)

# ---------------------------------------------------- progression deltas
def role_quality_longitudinal_data():
    """Per-conversation 2nd-1st and 3rd+-1st deltas.

    Primary source: server-side R1-R6 role-quality turn_level_scores.csv.
    Fallback: R4_paired_progression_detail.csv (composite-score deltas) —
    layout identical, displayed numbers differ, warning printed.
    """
    turn_scores_path = Path(os.environ.get(
        "R4_TURN_SCORES",
        BASE.parent.parent
        / "downstream/Role-specific/output/metrics/R4_Evaluator"
        / "scores/turn_level_scores.csv"))
    if turn_scores_path.is_file():
        delta_label = "R1-R6 role quality"
        role_turns = pd.read_csv(turn_scores_path)
        role_turns["target_turn_id"] = role_turns["target_turn_id"].astype(str)
        role_turns["turn_key"] = list(zip(
            role_turns["case_id"], role_turns["conversation_id"],
            role_turns["target_turn_id"]))
        model_turn_sets = [set(g["turn_key"]) for _, g in
                           role_turns.groupby("candidate_model", sort=True)]
        common_turn_keys = set.intersection(*model_turn_sets)
        role_turns = role_turns[role_turns["turn_key"].isin(common_turn_keys)]\
            .rename(columns={"candidate_model": "model"})
        delta_rows = []
        for (model, case_id, conversation_id), group in role_turns.groupby(
                ["model", "case_id", "conversation_id"], sort=True):
            first = group.loc[group["segment_index"].eq(1), "role_quality_score"]
            second = group.loc[group["segment_index"].eq(2), "role_quality_score"]
            later = group.loc[group["segment_index"].ge(3), "role_quality_score"]
            if len(first) != 1:
                continue
            delta_rows.append({
                "model": model, "case_id": case_id,
                "conversation_id": conversation_id,
                "delta_second_first": (float(second.iloc[0] - first.iloc[0])
                                       if len(second) == 1 else np.nan),
                "delta_later_first": (float(later.mean() - first.iloc[0])
                                      if len(later) else np.nan),
            })
        role_det = pd.DataFrame(delta_rows)
    else:
        delta_label = "turn-level composite score"
        print("[warn] turn_level_scores.csv not found at\n"
              f"       {turn_scores_path}\n"
              "       -> falling back to R4_paired_progression_detail.csv "
              "(composite-score deltas).\n"
              "       Layout is identical; header numbers, Improved (%) and "
              "the panel-a x caption\n"
              "       will differ from the R1-R6 render. Set R4_TURN_SCORES "
              "to override.")
        role_det = pd.read_csv(DATA / "R4_paired_progression_detail.csv")\
            .query("analysis_set=='common_turn'")\
            [["model", "case_id", "conversation_id",
              "delta_second_first", "delta_later_first"]].copy()

    def case_cluster_ci(frame, value_column, seed):
        case_values = [g[value_column].dropna().to_numpy(float)
                       for _, g in frame.groupby("case_id", sort=True)]
        case_values = [v for v in case_values if len(v)]
        rng_ci = np.random.default_rng(seed)
        estimates = []
        for _ in range(1000):
            sampled = rng_ci.integers(0, len(case_values), size=len(case_values))
            estimates.append(np.concatenate(
                [case_values[k] for k in sampled]).mean())
        return np.quantile(estimates, [0.025, 0.975])

    summary_rows = []
    for model_index, model in enumerate(ORDER):
        mrows = role_det[role_det["model"].eq(model)]
        for delta_index, delta_name in enumerate(
                ("delta_second_first", "delta_later_first")):
            eligible = mrows.dropna(subset=[delta_name])
            ci_low, ci_high = case_cluster_ci(
                eligible, delta_name, 20260806 + 10 * model_index + delta_index)
            summary_rows.append({
                "model": model, "delta_type": delta_name,
                "mean_delta": eligible[delta_name].mean(),
                "ci95_low": ci_low, "ci95_high": ci_high,
            })
    role_dsum = pd.DataFrame(summary_rows)
    return (role_det, role_dsum,
            role_det["delta_second_first"].mean(),
            role_det["delta_later_first"].mean(),
            int(role_det.groupby("model")["delta_second_first"].count().min()),
            int(role_det.groupby("model")["delta_later_first"].count().min()),
            delta_label)


(ROLE_DET, ROLE_DSUM, ROLE_POOLED_SECOND, ROLE_POOLED_LATER,
 ROLE_SECOND_SUPPORT, ROLE_LATER_SUPPORT, DELTA_LABEL) = \
    role_quality_longitudinal_data()

# --------------------------------------------------------------- geometry
# Composite (v6) constants; each panel band is cut out of the 8.90-in page
# and rendered as its own figure, so proportions match the composite 1:1.
FW, COMP_FH = 6.689, 8.90
A_LET, A_AXTOP, A_AXBOT = 0.9975, 0.9460, 0.6760
B_LET, B_AXTOP, B_AXBOT = 0.6320, 0.6070, 0.4050
C_LET, C_AXTOP, C_AXBOT = 0.3640, 0.3480, 0.0960
KEY_PAD, HDR_PAD = 0.0045, 0.0050

BANDS = {                       # composite-fraction span of each panel band
    "a": (0.6190, 1.0000),
    "b": (0.3625, 0.6360),
    "c": (0.0040, 0.3680),
}

AX_L = 0.152
A_W1, A_GAP = 0.435, 0.020
A_X2 = AX_L + A_W1 + A_GAP
A_W2 = 0.996 - A_X2

Y_TOP = -1.80                   # in-axes headroom for column headers (a)
COLHDR_Y = -1.12

class Band:
    """Maps composite-page fractions into one panel's own figure."""
    def __init__(self, key):
        self.lo, self.hi = BANDS[key]
        self.h_in = (self.hi - self.lo) * COMP_FH
        self.fig = plt.figure(figsize=(FW, self.h_in))
    def y(self, comp_frac):                 # composite y -> panel y
        return (comp_frac - self.lo) / (self.hi - self.lo)
    def dy(self, comp_dfrac):               # composite pad -> panel pad
        return comp_dfrac / (self.hi - self.lo)
    def rect(self, x0, y_bot, w, y_top):
        return [x0, self.y(y_bot), w, self.y(y_top) - self.y(y_bot)]

def letter(fig, x, y, s):
    if ADD_LETTERS:
        fig.text(x, y, s, fontsize=9.5, fontweight="bold", va="top", ha="left")

def hdr(fig, x, y, text, fs=6.1, va="bottom", ha="left"):
    fig.text(x, y, text, fontsize=fs, color=GREY, va=va, ha=ha,
             linespacing=1.38)

def kde(vals, lo, hi, npts=240):
    v = np.asarray(vals, float)
    bw = max(1.06 * v.std(ddof=1) * len(v) ** (-1 / 5), 0.012)
    xs = np.linspace(max(lo, v.min() - 2.2 * bw), min(hi, v.max() + 2.2 * bw), npts)
    dens = np.exp(-0.5 * ((xs[:, None] - v[None, :]) / bw) ** 2).sum(1)
    return xs, dens / dens.max()

# ==================================================================
# Panel a - rainclouds (left) + specialist ranges (right), shared names
# ==================================================================
def draw_a_left(band):
    fig = band.fig
    rng = np.random.default_rng(4242)
    ax = fig.add_axes(band.rect(AX_L, A_AXBOT, A_W1, A_AXTOP))
    amp, n_dots = 0.42, 56
    for i, m in enumerate(ORDER):
        c = fam_c(m)
        if i % 2 == 1:
            ax.axhspan(i - 0.5, i + 0.5, color=ZEBRA, zorder=0)
        dm = ROLE_DET[ROLE_DET.model == m]
        for sign, col_name in ((-1, "delta_second_first"), (1, "delta_later_first")):
            v = dm[col_name].dropna().to_numpy()
            xs, d = kde(v, -1, 1)
            ax.fill_between(xs, i, i + sign * d * amp, facecolor=c, alpha=0.22,
                            lw=0, zorder=1.6)
            ax.plot(xs, i + sign * d * amp, color=c, lw=0.75, zorder=2)
            samp = np.sort(v)[np.linspace(0, len(v) - 1, min(n_dots, len(v))).astype(int)]
            jit = rng.uniform(0.26, amp * 0.90, size=len(samp))   # outer band only
            ax.plot(samp, i + sign * jit, ls="none", marker="o", ms=1.3,
                    mfc=c, mec="none", alpha=0.30, zorder=2.2)
        s2 = ROLE_DSUM[(ROLE_DSUM.model == m) & (ROLE_DSUM.delta_type == "delta_second_first")].iloc[0]
        s3 = ROLE_DSUM[(ROLE_DSUM.model == m) & (ROLE_DSUM.delta_type == "delta_later_first")].iloc[0]
        # clean inner lane: heavier CI whisker + haloed mean marker
        for s, sign, mk, mfc_ in ((s2, -1, "o", "white"), (s3, 1, "^", c)):
            yy = i + sign * 0.155
            ax.errorbar(s.mean_delta, yy,
                        xerr=[[s.mean_delta - s.ci95_low], [s.ci95_high - s.mean_delta]],
                        fmt="none", ecolor=c, elinewidth=1.05, capsize=1.8,
                        capthick=1.05, zorder=3.6)
            ax.plot(s.mean_delta, yy, marker=mk, ms=5.6, mfc="white",
                    mec="white", mew=0, zorder=3.8)          # halo
            ax.plot(s.mean_delta, yy, marker=mk, ms=4.0, mfc=mfc_, mec=c,
                    mew=0.95, zorder=4)
        p2 = 100 * (dm.delta_second_first.dropna() > 0).mean()
        p3 = 100 * (dm.delta_later_first.dropna() > 0).mean()
        ax.text(1.19, i - 0.245, f"{p2:.0f}", ha="center", va="center",
                fontsize=5.6, fontweight="bold", color=c)
        ax.text(1.19, i + 0.245, f"{p3:.0f}", ha="center", va="center",
                fontsize=5.6, fontweight="bold", color=c)
    ax.axvline(0, color="#9A9A9A", lw=0.8, ls=(0, (3, 2)), zorder=0.8)
    ax.plot([1.05, 1.05], [N - 0.5, -0.5], color="#AAAAAA", lw=0.85, zorder=2.6)
    ax.text(1.19, COLHDR_Y, "Improved\n(%)", ha="center", va="center",
            fontsize=5.9, fontweight="bold", color=GREY, linespacing=1.1)
    ax.set_ylim(N - 0.5, Y_TOP)
    model_rows(ax, 6.2, labels=True)
    ax.set_xlim(-1.06, 1.38)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xticklabels(["-1", "-0.5", "0", "0.5", "1"], fontsize=6.0)
    ax.spines["bottom"].set_bounds(-1.0, 1.05)
    xlabel_below(ax, f"Within-conversation change\nin {DELTA_LABEL}",
                 0.43, 6.6, 6.0)
    strip_axes(ax)

def draw_a_right(band):
    fig = band.fig
    ax = fig.add_axes(band.rect(A_X2, A_AXBOT, A_W2, A_AXTOP))
    xlo, rule = 0.185, 1.0
    fs_lab = 5.3
    ax.set_xlim(xlo, 1.165); ax.set_ylim(N - 0.5, Y_TOP)
    fig.canvas.draw()
    _w = {}
    W = lambda s: _w.setdefault(s, measure(ax, s, fs_lab))
    lanes = {}              # gap index -> list of (x0, x1) intervals taken

    def lane_free(gap, x0, x1):
        return all(x1 <= a or b <= x0 for a, b in lanes.get(gap, []))

    def lane_take(gap, x0, x1):
        lanes.setdefault(gap, []).append((x0, x1))

    def stacked(i, text, x_anchor, below):
        w = W(text)
        gap0 = i if below else i - 1
        for gap, is_below in ((gap0, below), (i - 1 if below else i, not below)):
            if gap < 0 or gap > N - 1:
                continue                       # never above row 0 / below last
            xc = min(max(x_anchor, xlo + 0.004 + w / 2), rule - 0.012 - w / 2)
            placed = False
            for xc_try in (xc, xc - 0.06, xc + 0.06, xc - 0.12, xc + 0.12):
                xc_try = min(max(xc_try, xlo + 0.004 + w / 2), rule - 0.012 - w / 2)
                if lane_free(gap, xc_try - w / 2 - 0.008, xc_try + w / 2 + 0.008):
                    xc, placed = xc_try, True
                    break
            if not placed:
                continue
            lane_take(gap, xc - w / 2 - 0.008, xc + w / 2 + 0.008)
            sgn = 1 if is_below else -1
            ax.plot([x_anchor, xc], [i + sgn * 0.08, i + sgn * 0.27], lw=0.5,
                    color="#B5B5B5", zorder=2.8, clip_on=False)
            ax.text(xc, i + sgn * 0.29, text, ha="center",
                    va="top" if is_below else "bottom",
                    fontsize=fs_lab, color=GREY, zorder=3.5)
            return
        ax.text(rule - 0.012, i, text, ha="right", va="center",
                fontsize=fs_lab, color=GREY, zorder=3.5)

    for i, m in enumerate(ORDER):
        c = fam_c(m); d = DISP[m]; row = imb.loc[d]
        sm = spec[spec.model == m]
        if i % 2 == 1:
            ax.axhspan(i - 0.5, i + 0.5, color=ZEBRA, zorder=0)
        ax.plot([row.minimum_specialty_score, row.maximum_specialty_score], [i, i],
                color=c, lw=2.4, alpha=0.45, solid_capstyle="round", zorder=2)
        ax.plot(sm.mean_role_score, [i] * len(sm), ls="none", marker="o", ms=2.5,
                mfc="white", mec=c, mew=0.8, zorder=3)
        ax.plot(MEAN[m], i, marker="D", ms=4.3, mfc=c, mec="white", mew=0.5,
                zorder=4)
        wk = ABBR.get(row.weakest_specialist, row.weakest_specialist)
        st = ABBR.get(row.strongest_specialist, row.strongest_specialist)
        x_min, x_max = row.minimum_specialty_score, row.maximum_specialty_score
        if x_min - 0.016 - W(wk) >= xlo + 0.004:
            ax.text(x_min - 0.016, i, wk, ha="right", va="center",
                    fontsize=fs_lab, color=GREY, zorder=3.5)
        else:
            stacked(i, wk, max(x_min, xlo + 0.05), below=(i != N - 1))
        if x_max + 0.016 + W(st) <= rule - 0.014:
            ax.text(x_max + 0.016, i, st, ha="left", va="center",
                    fontsize=fs_lab, color=GREY, zorder=3.5)
        else:
            stacked(i, st, min(x_max, rule - 0.05), below=(i == 0))
        ax.text(1.082, i, f"{row.specialty_score_range:.2f}", ha="center",
                va="center", fontsize=6.2, fontweight="bold", color=INK)
    ax.plot([rule, rule], [N - 0.5, -0.5], color="#AAAAAA", lw=0.85, zorder=2.6)
    ax.text(1.155, COLHDR_Y, "Within-\nmodel range", ha="right", va="center",
            fontsize=5.9, fontweight="bold", color=GREY, linespacing=1.1)
    model_rows(ax, 6.2, labels=False)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=6.0)
    for xt in (0.2, 0.4, 0.6, 0.8):
        ax.plot([xt, xt], [N - 0.5, -0.5], color=LGREY, lw=0.6, zorder=0.5)
    ax.spines["bottom"].set_bounds(0.2, 1.0)
    xlabel_below(ax, "Mean role-conditioned score", 0.44, 6.6, 6.0)
    strip_axes(ax)

def panel_a():
    band = Band("a"); fig = band.fig
    letter(fig, 0.0060, band.y(A_LET), "a")
    kl = [
        Line2D([], [], marker="o", ls="none", ms=3.5, mfc="white", mec=INK,
               mew=0.85, label="2nd \u2212 1st (upper)"),
        Line2D([], [], marker="^", ls="none", ms=3.5, mfc=INK, mec=INK,
               label="3rd+ \u2212 1st (lower)"),
        mpatches.Patch(facecolor="#CFCFCF", edgecolor="#9A9A9A", lw=0.5,
                       label="Density + samples"),
    ]
    lg1 = fig.legend(handles=kl, loc="lower left",
                     bbox_to_anchor=(0.0240, band.y(A_AXTOP) + band.dy(KEY_PAD)),
                     ncol=3, frameon=False, fontsize=5.8, handletextpad=0.35,
                     columnspacing=0.9, handlelength=1.0)
    kr = [
        Line2D([], [], marker="o", ls="none", ms=3.5, mfc="white", mec=INK,
               mew=0.75, label="Specialist-role mean"),
        Line2D([], [], marker="D", ls="none", ms=3.9, mfc=INK, mec="white",
               mew=0.5, label="Overall model mean"),
        Line2D([], [], color="#9A9A9A", lw=2.2, alpha=0.8,
               label="Min\u2013max across roles"),
    ]
    fig.legend(handles=kr, loc="lower right",
               bbox_to_anchor=(0.9960, band.y(A_AXTOP) + band.dy(KEY_PAD)),
               ncol=3, frameon=False, fontsize=5.7, handletextpad=0.35,
               columnspacing=0.7, handlelength=1.0)
    fig.canvas.draw()
    key_top = lg1.get_window_extent().transformed(
        fig.transFigure.inverted()).y1
    hdr(fig, 0.0300, key_top + band.dy(HDR_PAD),
        f"Pooled mean change {ROLE_POOLED_SECOND:+.3f} (2nd \u2212 1st) and "
        f"{ROLE_POOLED_LATER:+.3f} (3rd+ \u2212 1st);\n"
        f"{ROLE_SECOND_SUPPORT} and {ROLE_LATER_SUPPORT} paired conversations "
        "per model; Improved, strictly positive change")
    hdr(fig, A_X2 + 0.006, key_top + band.dy(HDR_PAD),
        "Ten most frequent specialist roles;\n"
        "common support = 56\u2013513 turns per model-role")
    draw_a_left(band); draw_a_right(band)
    return fig, "Fig4a_progression_specialist"

# ==================================================================
# Panel b - combined quality + reference profile (full width)
# ==================================================================
def panel_b():
    band = Band("b"); fig = band.fig
    letter(fig, 0.0060, band.y(B_LET), "b")
    hdr(fig, 0.0300, band.y(B_AXTOP) + band.dy(HDR_PAD),
        "Model-level Spearman \u03c1 = 0.52; turn-level \u03c1 = 0.21 "
        "(95% CI 0.18\u20130.23)", fs=6.3)
    handles = [
        Line2D([], [], marker="o", ls="-", color=INK, ms=4.2, mfc="#555555",
               mec="white", mew=0.5, lw=1.0, label="Role mean (95% CI)"),
        mpatches.Patch(facecolor="#C9C9C9", edgecolor="none",
                       label="Turn-level IQR; median tick"),
        Line2D([], [], marker="D", ls="none", ms=5.0, mfc="white", mec="#3A3A3A",
               mew=0.95, label="Reference-content mean"),
    ]
    fig.legend(handles=handles, loc="lower right",
               bbox_to_anchor=(0.9960, band.y(B_AXTOP) + band.dy(KEY_PAD - 0.0015)),
               ncol=3, frameon=False, fontsize=6.0, handletextpad=0.45,
               columnspacing=1.1, handlelength=1.3)
    ax = fig.add_axes(band.rect(AX_L, B_AXBOT, 0.996 - AX_L - 0.004, B_AXTOP))
    for i, m in enumerate(ORDER):
        c = fam_c(m)
        if i % 2 == 1:
            ax.axhspan(i - 0.5, i + 0.5, color=ZEBRA, zorder=0)
        ax.barh(i, Q3[m] - Q1[m], left=Q1[m], height=0.52, color=tint(c, 0.30),
                zorder=1.5, edgecolor="none")
        ax.vlines(MED[m], i - 0.30, i + 0.30, color=c, lw=1.9, zorder=2.4)
        ax.plot([REF[m], MEAN[m]], [i, i], color="#9A9A9A", lw=1.0, zorder=3)
        ax.plot(REF[m], i, marker="D", ms=5.4, mfc="white", mec="#3A3A3A",
                mew=0.95, zorder=4)
        ax.errorbar(MEAN[m], i, xerr=[[MEAN[m] - CI[m][0]], [CI[m][1] - MEAN[m]]],
                    fmt="none", ecolor=INK, elinewidth=0.95, capsize=1.6,
                    capthick=0.95, zorder=4.5)
        ax.plot(MEAN[m], i, marker="o", ms=4.2, mfc=c, mec="white", mew=0.55,
                zorder=5)
        ax.text(1.076, i, f"{MEAN[m] - REF[m]:+.2f}", ha="center", va="center",
                fontsize=6.3, fontweight="bold", color=INK)
    ax.plot([1.0, 1.0], [N - 0.5, -0.5], color="#AAAAAA", lw=0.9, zorder=2.6)
    ax.text(1.076, -1.10, "Role \u2212\nreference", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color=GREY, linespacing=1.12)
    ax.set_ylim(N - 0.5, -1.72)
    model_rows(ax, 6.2, labels=True)
    ax.set_xlim(-0.01, 1.152)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="x", labelsize=6.2)
    for xt in (0.2, 0.4, 0.6, 0.8):
        ax.plot([xt, xt], [N - 0.5, -0.5], color=LGREY, lw=0.6, zorder=0.5)
    ax.spines["bottom"].set_bounds(0.0, 1.0)
    xlabel_below(ax, "Score on the common-turn evaluation set", 0.435, 6.8, 6.2)
    strip_axes(ax)
    return fig, "Fig4b_quality_reference_profile"

# ==================================================================
# Panel c - failure-mode heatmap (full width)
# ==================================================================
def panel_c():
    band = Band("c"); fig = band.fig
    letter(fig, 0.0060, band.y(C_LET), "c")
    hdr(fig, 0.0300, band.y(C_AXTOP) + band.dy(HDR_PAD),
        "Violations per 100 eligible turns; * repetition and cross-turn "
        "inconsistency use later-turn eligibility only (963 vs 1,708 turns)",
        fs=6.3)
    M = np.array([[FR.loc[m, fid] for fid in FIDS] for m in ORDER])
    ax = fig.add_axes(band.rect(AX_L, C_AXBOT, 0.952 - AX_L - 0.012, C_AXTOP))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=70, aspect="auto")
    for i in range(N):
        for j in range(len(FIDS)):
            v = M[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.9,
                    color="white" if v > 38 else INK)
    ax.set_xticks(np.arange(len(FIDS)))
    ax.set_xticklabels([FNAME[f] + ("*" if f in ("N8", "N9") else "") for f in FIDS],
                       rotation=33, ha="right", fontsize=6.2)
    model_rows(ax, 6.2, labels=True)
    ax.tick_params(length=0, pad=6, axis="y")
    ax.tick_params(length=0, pad=1, axis="x")
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for i, m in enumerate(ORDER):
        ax.add_patch(mpatches.Rectangle((-0.0075, i - 0.5), 0.0045, 1.0,
                     transform=trans, clip_on=False, facecolor=fam_c(m),
                     edgecolor="none"))
    ax.set_xticks(np.arange(-0.5, len(FIDS)), minor=True)
    ax.set_yticks(np.arange(-0.5, N), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(INK); s.set_linewidth(0.8)
    cax = fig.add_axes(band.rect(0.952, C_AXBOT, 0.010, C_AXTOP))
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=6.0, length=2)
    cb.outline.set_linewidth(0.6)
    return fig, "Fig4c_failure_heatmap"

for fig, stem in (panel_a(), panel_b(), panel_c()):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.svg")
    fig.savefig(OUT / f"{stem}.png", dpi=600)
    plt.close(fig)
print("done ->", sorted(p.name for p in OUT.glob("Fig4*_*.png")
                        if "v2" not in p.name))
