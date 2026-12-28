import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
SIM_DIR = ROOT / "simulations"
TEX_FIG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"F:\sicg-tex\figures\component_coverage.pdf")

ab = pd.read_csv(SIM_DIR / "results_SICG_SUMMARY.csv")
bm_sum = pd.read_csv(SIM_DIR / "results_SICG_BM_SUMMARY.csv")

BLOCKS_A = [
    ("Continuous\nphase two", ["HbA1c", "eGFR", "Insulin", "BMI"]),
    ("Categorical\nphase two", ["rs4506565 1", "rs4506565 2", "Smoke 2", "Smoke 3"]),
    ("Age-by-insulin\ninteraction", ["Age:Insulin"]),
]

METHODS_A = [
    ("PACK_SINGLE", "Packed single fit",   "#94A3B8"),
    ("UNPACK",      "Unpacked bootstrap",  "#2A7B76"),
    ("PACK",        "Packed bootstrap",    "#1E4E6E"),
    ("DROPOUT",     "MC-dropout",          "#B87333"),
    ("SWAG",        "SWAG",                "#6C5B7B"),
]

# Copied from results_SICG_COMBINED.RData; update by hand after a rerun.
cov_mat = np.array([
    [0.459, 0.790, 0.881, 0.538, 0.537],
    [0.860, 0.959, 0.972, 0.905, 0.865],
    [0.012, 0.280, 0.292, 0.000, 0.004],
])

ROWS_B = [
    ("SBP (dietary)\nlog-sodium",    "SBP (Gaussian)", "continuous"),
    ("SBP (dietary)\ninteraction",   "SBP (Gaussian)", "interaction"),
    ("HTN (dietary)\nlog-sodium",    "HTN (Binomial)", "continuous"),
    ("HTN (dietary)\ninteraction",   "HTN (Binomial)", "interaction"),
    ("Cox (survival)\ncontinuous",   "Cox",            "continuous"),
    ("Cox (survival)\ncategorical",  "Cox",            "categorical"),
    ("Cox (survival)\ninteraction",  "Cox",            "interaction"),
]

METHODS_B = [
    ("Bootstrap",  "Packed bootstrap", "#1E4E6E"),
    ("MC-Dropout", "MC-dropout",       "#B87333"),
    ("SWAG",       "SWAG",             "#6C5B7B"),
]

ratio_mat = np.zeros((len(ROWS_B), len(METHODS_B)))
for i, (_, mod, vt) in enumerate(ROWS_B):
    for j, (m_key, _, _) in enumerate(METHODS_B):
        sub = bm_sum[(bm_sum["Model"] == mod) & (bm_sum["VarType"] == vt) & (bm_sum["Method"] == m_key)]
        assert len(sub) == 1, f"Missing {mod}/{vt}/{m_key}"
        ratio_mat[i, j] = float(sub["Ratio_vs_None"].iloc[0])

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#2C3E50",
    "axes.linewidth": 0.85,
})

COL_GRID = "#D9E0E7"
COL_TEXT = "#111827"
COL_REF  = "#2C3E50"

fig, (ax_a, ax_b) = plt.subplots(
    2, 1, figsize=(6.9, 6.3),
    gridspec_kw={"height_ratios": [1.0, 1.45], "hspace": 0.38},
)
fig.subplots_adjust(left=0.135, right=0.975, top=0.895, bottom=0.075)

x = np.arange(len(BLOCKS_A)) * 1.12
n_m = len(METHODS_A)
width = 0.175
offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * width

ax_a.set_axisbelow(True)
ax_a.yaxis.grid(True, color=COL_GRID, linewidth=0.65, zorder=0)
ax_a.axhline(0.95, color=COL_REF, linestyle=(0, (5, 4)), linewidth=1.15, zorder=2)
ax_a.text(x[-1] + 0.48, 0.968, "0.95", ha="right", va="bottom", fontsize=9.2, color=COL_REF)

for j, (m_key, m_lab, col) in enumerate(METHODS_A):
    vals = cov_mat[:, j]
    bars = ax_a.bar(x + offsets[j], vals, width=width * 0.90, color=col, edgecolor="none", zorder=3)
    is_focal = (m_key == "PACK")
    for k, (bar, v) in enumerate(zip(bars, vals)):
        cx = bar.get_x() + bar.get_width() / 2.0
        # Offsets keep labels clear of the 0.95 line and of each other.
        if (k, m_key) in {(0, "PACK"), (1, "UNPACK"), (1, "DROPOUT"), (1, "SWAG")}:
            y_txt, va_txt, txt_col = v - 0.032, "top", "white"
        elif k == 1 and m_key == "PACK_SINGLE":
            y_txt, va_txt, txt_col = v - 0.032, "top", COL_TEXT
        elif k == 2 and m_key == "UNPACK":
            cx -= 0.025
            y_txt, va_txt, txt_col = v + 0.016, "bottom", COL_TEXT
        elif k == 2 and m_key == "PACK":
            cx += 0.025
            y_txt, va_txt, txt_col = v + 0.016, "bottom", COL_TEXT
        elif k == 2 and m_key == "DROPOUT":
            cx += 0.005
            y_txt, va_txt, txt_col = v + 0.016, "bottom", COL_TEXT
        elif k == 2 and m_key == "SWAG":
            cx += 0.025
            y_txt, va_txt, txt_col = v + 0.016, "bottom", COL_TEXT
        elif k == 0 and m_key == "DROPOUT":
            cx -= 0.018
            y_txt, va_txt, txt_col = v + 0.016, "bottom", COL_TEXT
        elif k == 0 and m_key == "SWAG":
            cx += 0.022
            y_txt, va_txt, txt_col = v + 0.016, "bottom", COL_TEXT
        else:
            y_txt, va_txt, txt_col = v + 0.016, "bottom", COL_TEXT
        ax_a.text(
            cx,
            y_txt,
            f"{v:.3f}",
            ha="center",
            va=va_txt,
            fontsize=7.8,
            fontweight="bold" if is_focal else "normal",
            color=txt_col,
            zorder=5,
        )

ax_a.set_xticks(x)
ax_a.set_xticklabels([b[0] for b in BLOCKS_A], fontsize=9.3, color=COL_TEXT)
ax_a.set_ylim(0.0, 1.09)
ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax_a.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=9.0, color=COL_TEXT)
ax_a.set_ylabel("Empirical 95% CI coverage", fontsize=9.6, color=COL_TEXT, labelpad=6)
ax_a.set_title("(a) Coverage in survival SampleE (SRS, $m = 5$)", fontsize=9.6, fontweight="bold", loc="left", pad=8, color=COL_TEXT)
ax_a.spines["top"].set_visible(False)
ax_a.spines["right"].set_visible(False)
ax_a.tick_params(axis="x", length=3.5, width=0.75, color=COL_REF)
ax_a.tick_params(axis="y", length=3.5, width=0.75, color=COL_REF)

y_groups = np.arange(len(ROWS_B))[::-1] * 1.15
bar_h = 0.33
sub_offs = [bar_h, 0.0, -bar_h]

ax_b.set_xscale("log")
ax_b.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax_b.set_axisbelow(True)
ax_b.xaxis.grid(True, which="major", color=COL_GRID, linewidth=0.65, zorder=0)
ax_b.axvline(1.0, color=COL_REF, linestyle="-", linewidth=0.95, zorder=2.5)

div_y = 0.5 * (y_groups[3] + y_groups[4])
ax_b.axhline(div_y, color="#CBD5E1", linestyle="-", linewidth=0.7, zorder=1)

for j, (m_key, m_lab, col) in enumerate(METHODS_B):
    is_focal = (m_key == "Bootstrap")
    for i, yg in enumerate(y_groups):
        v = ratio_mat[i, j]
        yy = yg + sub_offs[j]
        if v >= 1.0:
            ax_b.barh(yy, v - 1.0, left=1.0, height=bar_h * 0.88, color=col, edgecolor="none", zorder=3)
            lbl_x = v * 1.10
            ha = "left"
        else:
            ax_b.barh(yy, 1.0 - v, left=v, height=bar_h * 0.88, color=col, edgecolor="none", zorder=3)
            lbl_x = v * 0.92
            ha = "right"
        txt = f"{v:.1f}×" if v >= 10 else f"{v:.2f}×"
        ax_b.text(
            lbl_x,
            yy,
            txt,
            ha=ha,
            va="center",
            fontsize=7.8,
            fontweight="bold" if is_focal else "normal",
            color=COL_TEXT,
            zorder=5,
        )

ax_b.set_yticks(y_groups)
ax_b.set_yticklabels([r[0] for r in ROWS_B], fontsize=8.4, color=COL_TEXT, linespacing=1.02)
ax_b.set_xlim(0.45, 115.0)
ax_b.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100])
ax_b.set_xticklabels(["0.5×", "1×", "2×", "5×", "10×", "20×", "50×", "100×"], fontsize=8.6, color=COL_TEXT)
ax_b.set_ylim(y_groups[-1] - 0.62, y_groups[0] + 0.62)
ax_b.set_xlabel(r"Median multiple of packed single-fit $B$ ($\log_{10}$ scale)", fontsize=9.4, color=COL_TEXT, labelpad=6)
ax_b.set_title("(b) Between-imputation variance $B$ vs packed single fit", fontsize=9.6, fontweight="bold", loc="left", pad=8, color=COL_TEXT)
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)
ax_b.tick_params(axis="x", length=3.5, width=0.75, color=COL_REF)
ax_b.tick_params(axis="y", length=0, pad=5)

handles = [Patch(facecolor=col, edgecolor="none", label=lab) for _, lab, col in METHODS_A]
fig.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.515, 0.992),
    ncol=5,
    frameon=False,
    fontsize=8.8,
    handlelength=1.4,
    handleheight=0.85,
    handletextpad=0.45,
    columnspacing=1.5,
)

fig.savefig(TEX_FIG)
fig.savefig(SIM_DIR / "component_coverage.pdf")
fig.savefig(SIM_DIR / "component_coverage.png", dpi=220)
plt.close(fig)
print("Saved:", TEX_FIG)
