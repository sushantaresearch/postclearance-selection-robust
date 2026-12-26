"""N17: the naive inspected mean of Table 5 split into its two sources. See Section 5.2 of the paper.
Usage:  python run_n17.py <path to the folder revision>       (generator only, no model is fitted; seconds)
Made by AI (Claude, model Opus 5.6) on 26 Dec 2026.
"""
import csv, os, sys
import numpy as np

RUNS = os.path.abspath(sys.argv[1]); HERE = os.path.join(RUNS, "N17"); sys.path.insert(0, os.path.join(RUNS, "lib"))
import seps_r1_lib as L          # noqa: E402

PRINTED = {"benign": 198.1, "confounded": 221.6, "realistic": 20.0}          # Table 5, column "Naive"
rows = []
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
L.write_environment(HERE, os.path.join(HERE, "run_n17.py"))
for tag, conf, band in (("benign", False, False), ("confounded", True, False), ("realistic", True, True)):
    out, sel, err = [], [], []
    for i in range(12):
        d = L.gen(3000 + i, 60000, conf, band); R, Dc, cold = d["R"], d["Dc"], d["cold"]
        a = R[~cold].mean() / R.mean(); s = R[Dc].mean() / R[~cold].mean(); e = R[Dc].mean() / R.mean() - 1
        assert not Dc[cold].any() and abs(a * s - 1 - e) < 1e-12
        out.append(a); sel.append(s); err.append(e)
    assert abs(round(100 * np.mean(err), 1) - PRINTED[tag]) < 1e-9, (tag, 100 * np.mean(err))
    for k, v in (("outside_over_all", out), ("inspected_over_outside", sel), ("naive_error", err)):
        rows.append(dict(regime=tag, quantity=k, mean="%.10g" % np.mean(v), minimum="%.10g" % np.min(v), maximum="%.10g" % np.max(v)))
with open(os.path.join(HERE, "results", "n17_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, ["regime", "quantity", "mean", "minimum", "maximum"]); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
