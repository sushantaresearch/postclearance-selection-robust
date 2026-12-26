"""Draw Figures 2 to 5 of the paper and Figure S1 from the run logs.

Every plotted value is read from a log or results file; none is typed here.
No title inside the figure (it is in the caption); every series has its own marker or
hatch, so the figures read in greyscale.

Usage:  python make_result_figures.py <path to the folder revision> <output folder>
Made by AI (Claude, model Opus 5.6) on 25 Dec 2026 for the author.
"""
import csv, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS, OUT = sys.argv[1], sys.argv[2]
log = lambda n: open(os.path.join(RUNS, "N0", "logs", n + ".py.log"), encoding="utf-8").read()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False, "hatch.linewidth": 0.6})
K, G, LG = "#1a1a1a", "#7f7f7f", "#d9d9d9"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), metadata={"CreationDate": None, "Creator": None, "Producer": None}); fig.savefig(os.path.join(OUT, name + "_check.png"), dpi=200); plt.close(fig)


# ---- Figure 2: percent error by estimator and regime (paper1_backbone.py, block B)
t = log("paper1_backbone"); reg = []
for tag, nm in (("BENIGN ", "Benign"), ("CONFOUND-ONLY", "Confounded"), ("REALISTIC ", "Realistic")):
    s = t[t.index("[" + tag):]; s = s[:s.index("Manski")]
    reg.append((nm, [tuple(map(float, re.search(re.escape(k) + r"\s+([+-][\d.]+)\+/-([\d.]+)", s).groups())) for k in ("IPW_clr", "AIPW_clr", "PCA-AIPW(design)")]))
fig, ax = plt.subplots(figsize=(4.6, 2.8), layout="constrained")
for j, (lab, fc, h) in enumerate((("Clearance IPW", "white", "////"), ("Clearance AIPW", LG, ""), ("Design (post-clearance AIPW)", K, ""))):
    v = np.array([r[1][j] for r in reg]); x = np.arange(3) + (j - 1) * 0.27
    ax.bar(x, v[:, 0], 0.25, color=fc, edgecolor=K, hatch=h, linewidth=0.8, label=lab); ax.errorbar(x, v[:, 0], v[:, 1], fmt="none", ecolor=G if fc == K else K, capsize=2.5, lw=0.9)
ax.axhline(0, color=K, lw=0.8); ax.set_xticks(range(3), [r[0] for r in reg]); ax.tick_params(axis="x", length=0); ax.set_ylabel("Percent error of the estimate"); ax.set_ylim(-65, 48)
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.02))
save(fig, "fig1_identification_ladder")

# ---- Figure 3: coverage by stratum (paper1_coverage.py, part A) and the weighted version (N16)
t = log("paper1_coverage")
def row(name):
    m = re.search(re.escape(name) + r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", t); return [float(x) for x in m.groups()]
n12 = os.path.join(RUNS, "N12", "results", "n12_summary.csv"); n16 = os.path.join(RUNS, "N16", "results", "n16_summary.csv"); w = [r for r in csv.DictReader(open(n16, encoding="utf-8")) if r["part"] == "A" and r["setting"] == "29.6"][0]
S = [("One interval,\nclearance arm", row("marginal, clearance arm")), ("One interval,\npost-clearance,\nweighted", row("marginal, post-clearance arm (wtd 1/e_pca)")), ("By stratum,\nclearance arm", row("Mondrian, clearance arm")),
     ("By stratum,\npost-clearance,\nunweighted", row("Mondrian, post-clearance arm")), ("By stratum,\npost-clearance,\nweighted", [None, float(w["abs_band"]), float(w["abs_out"])])]
fig, ax = plt.subplots(figsize=(5.3, 3.0), layout="constrained"); ax.axhline(90, color=G, lw=0.9, ls="--", zorder=0); ax.text(2.0, 90.35, "nominal 90", fontsize=7, color="#555555", ha="center", va="bottom")
for i, (nm, v) in enumerate(S):
    none = i == 2
    if v[1] is not None and not none:
        ax.plot(i - 0.12, v[1], "o", ms=7, mfc=K, mec=K, label="Blind band" if i == 0 else None)
    if none:
        ax.text(i - 0.12, 72.2, "no interval\nfor the band", fontsize=7, ha="center", va="bottom")
    ax.plot(i + 0.12, v[2], "s", ms=6.5, mfc="white", mec=K, mew=1.1, label="Inspected region" if i == 0 else None)
ax.set_xticks(range(5), [s[0] for s in S]); ax.set_xlim(-0.5, 4.5); ax.set_ylim(70, 100); ax.set_ylabel("Coverage (%)"); ax.legend(loc="lower left", ncols=1)
save(fig, "fig2_coverage_by_stratum")

# ---- Figure 4: abstention (paper1_coverage.py, part B)
rr = [tuple(map(float, m)) for m in re.findall(r"\n\s+(\d+)%\s+([\d.]+)\s+([\d.]+)%", t[t.index("RISK-COVERAGE"):t.index("PART C")])]; rr = np.array(sorted(rr))
fig, ax = plt.subplots(1, 2, figsize=(5.3, 2.4), layout="constrained")
ax[0].plot(rr[:, 0], rr[:, 1], "-o", color=K, ms=4.5, lw=1.2); ax[0].set_ylabel("Mean absolute error,\nauto-decided declarations"); ax[0].set_ylim(0, 0.62)
ax[1].plot(rr[:, 0], rr[:, 2], "-s", color=K, ms=4.5, lw=1.2, mfc="white"); ax[1].set_ylabel("Recoverable duty in the\ndeferred set (%)"); ax[1].set_ylim(-3, 105)
for a, l in zip(ax, "ab"):
    a.set_xlabel("Share decided automatically (%)"); a.set_xticks(rr[:, 0]); a.text(-0.02, 1.07, "(%s)" % l, transform=a.transAxes, fontweight="bold", fontsize=9, ha="right")
save(fig, "fig3_risk_coverage")

# ---- Figure 5: overlap stress (paper1_coverage.py, part C) with the half-widths (N12)
o = np.array([[float(x) for x in l.split()] for l in t[t.index("cold_pca p5"):t.index("PART D")].splitlines()[1:7]])      # shift, p5, bias, sd, coverage, calibration cases
hw = [r for r in csv.DictReader(open(n12, encoding="utf-8")) if r["part"] == "overlap"]; assert [float(r["setting"]) for r in hw] == list(o[:, 0])
hw = np.array([float(r["half"]) for r in hw]); x = 100 * o[:, 1]
fig, ax = plt.subplots(1, 3, figsize=(5.4, 2.4), layout="constrained")
ax[0].axhline(0, color=G, lw=0.8); ax[0].errorbar(x, o[:, 2], o[:, 3], fmt="-o", color=K, ms=4.5, lw=1.2, capsize=2.5, elinewidth=0.8); ax[0].set_ylabel("Percent error of the estimate")
ax[1].axhline(90, color=G, lw=0.9, ls="--"); ax[1].plot(x, o[:, 4], "-s", color=K, ms=4.5, lw=1.2, mfc="white"); ax[1].set_ylim(70, 100); ax[1].set_ylabel("Band coverage (%)"); ax[1].text(24, 88.9, "nominal 90", fontsize=7, color="#555555", va="top")
ax[2].plot(x, hw, "-^", color=K, ms=5, lw=1.2, mfc=LG); ax[2].set_ylim(0, 15); ax[2].set_ylabel("Half-width of the band interval")
for a, l in zip(ax, "abc"):
    a.set_xscale("log"); a.set_xlim(32, 0.13); a.set_xticks([20, 5, 1, 0.2], ["20", "5", "1", "0.2"]); a.minorticks_off(); a.text(-0.02, 1.07, "(%s)" % l, transform=a.transAxes, fontweight="bold", fontsize=9, ha="right")
fig.supxlabel("Audit probability on the blind band, 5th percentile (%)", fontsize=8)
save(fig, "fig4_overlap_breakdown")

# ---- Figure S1: permutation importances (paper1_attribution.py)
t = log("paper1_attribution"); im = [(a.strip(), float(b), float(c)) for a, b, c in re.findall(r"\n    ([A-Z][A-Za-z ()]+?)\s{2,}([\d.]+) \+/- ([\d.]+)", t)]; assert len(im) == 3, im
nm = {"Valuation anomaly": "Valuation anomaly", "Tariff line (HS)": "Tariff line", "Importer history": "Importer history"}
fig, ax = plt.subplots(figsize=(4.6, 1.7), layout="constrained"); y = np.arange(3)[::-1]
ax.barh(y, [v[1] for v in im], 0.55, color=LG, edgecolor=K, linewidth=0.8); ax.errorbar([v[1] for v in im], y, xerr=[v[2] for v in im], fmt="none", ecolor=K, capsize=2.5, lw=0.9)
ax.set_yticks(y, [nm[v[0]] for v in im]); ax.tick_params(axis="y", length=0); ax.set_xlabel(r"Decrease in held-out $R^2$ when the feature is permuted")
save(fig, "fig5_feature_attribution")
print("values read:", reg, S, rr.tolist(), o.tolist(), hw.tolist(), im, sep="\n")
