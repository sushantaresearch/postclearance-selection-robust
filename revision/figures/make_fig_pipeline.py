"""Draw the method flowchart of the paper.

A schematic of Section 4: the declarations of one audit cycle with the two audited
subsets, the four stages with the proposition that governs each, and the allocation
step with its feedback to the next cycle. It shows no data and reads no results file.

Greyscale only. Smallest text 8.5 pt at the figure's width of 7.2 inches (6.4 pt in the review copy, where it is shown 5.4 inches wide). No title inside
the figure (the caption carries it). Vector PDF with embedded TrueType fonts.

Usage:  python3 make_fig_pipeline.py [output.pdf]
Needs matplotlib only. Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, SOFT, MID = "#000000", "#F0F0F0", "#D9D9D9"


def draw_pipeline(path):
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "standard",
                         "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(7.2, 4.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-3, 100.5)
    ax.set_ylim(0, 64.5)
    ax.axis("off")

    def box(x, y, w, h, fill, rounded=False, lw=0.9, z=2):
        style = "round,pad=0.0,rounding_size=1.8" if rounded else "square,pad=0.0"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fill, ec=INK, lw=lw, zorder=z))

    def head(x, y, text, ha="center", bold=True):
        ax.text(x, y, text, ha=ha, va="top", fontsize=(9.5 if bold else 9), fontweight=("bold" if bold else "normal"), color=INK, zorder=4)

    def body(x, y, text, ha="center", va="bottom"):
        ax.text(x, y, text, ha=ha, va=va, fontsize=8.5, color=INK, zorder=4, linespacing=1.3)

    def arrow(p, q, style="-", lw=0.9):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, ls=style, color=INK,
                                     shrinkA=0, shrinkB=0, zorder=3))

    # the declarations of one cycle (banner) and the two audited subsets inside it
    box(3, 43, 96, 20.5, "white", rounded=True)
    head(5.2, 62.0, "All declarations of the cycle: recorded features $X$", ha="left")
    box(5, 44.6, 41, 12.6, SOFT, rounded=True)
    head(25.5, 56.0, "Post-clearance audit $D^p$")
    body(25.5, 45.6, "audit probabilities set by design;\nduty $R$ observed if audited")
    box(56, 44.6, 41, 12.6, SOFT, rounded=True)
    head(76.5, 56.0, "Clearance inspection $D^c$")
    body(76.5, 45.6, "selective; the blind band $B$\nis never inspected")

    # four stages
    xs = [3, 27.5, 52, 76.5]
    w = 22.5
    y0, h = 19.5, 19.5
    names = ["Duty scoring", "Evaluation", "Targeting", "Calibrated abstention"]
    texts = ["score $\\hat m(x)$ fitted on\npost-clearance audits,\ncross-fitted",
             "estimate of $\\theta$ (Prop. 1),\nsensitivity interval\n(Prop. 3) and bounds",
             "rank by $\\hat m(x)$; audit the\ntop share $\\kappa$ (Prop. 4)",
             "conformal interval by\nstratum (Prop. 5); wide\nintervals to an officer"]
    for k, x in enumerate(xs):
        box(x, y0, w, h, SOFT)
        head(x + w / 2, y0 + h - 1.2, "Stage %d" % (k + 1))
        head(x + w / 2, y0 + h - 4.6, names[k], bold=False)
        body(x + w / 2, y0 + 1.3, texts[k])
    for a, b in zip(xs[:-1], xs[1:]):
        arrow((a + w, y0 + h / 2), (b, y0 + h / 2))

    # data into the stages
    arrow((14.25, 43), (14.25, y0 + h))                              # post-clearance audits -> stage 1
    arrow((38.75, 43), (38.75, y0 + h))                              # post-clearance audits -> stage 2
    arrow((60, 43), (48.2, y0 + h + 0.15), style=(0, (1.5, 1.8)))    # clearance inspections -> stage 2, bounds only
    body(62.5, 41.0, "bounds only (Prop. 2)", ha="left", va="center")

    # allocation step and its feedback to the audit design of the next cycle
    bx, by, bw, bh = 27.5, 2, 71.5, 11.5
    box(bx, by, bw, bh, MID)
    head(bx + bw / 2, by + bh - 1.2, "Allocation step (Prop. 6)")
    body(bx + bw / 2, by + 1.2, "minimum audit rate $b^\\star$ on the blind band,\nfrom the precision and calibration targets")
    arrow((38.75, y0), (38.75, by + bh))                             # stage 2 -> allocation (precision target)
    arrow((87.75, y0), (87.75, by + bh))                             # stage 4 -> allocation (calibration target)
    ax.plot([bx, -0.8, -0.8], [by + bh / 2, by + bh / 2, 50.9], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=3)
    arrow((-0.8, 50.9), (5, 50.9))
    body(14.25, by + bh / 2 + 1.0, "audit design of\nthe next cycle", va="bottom")
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "fig_pipeline_flowchart.pdf"
    f = draw_pipeline(out)
    plt.close(f)
    print("wrote", out)
