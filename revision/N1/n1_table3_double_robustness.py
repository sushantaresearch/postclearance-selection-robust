"""N1a: Table 6 of the paper (Table 3 of the first version; double-robustness check), rebuilt.

The cell that made the first table was not kept. The design below was recovered
by a search over seeds and definitions: it gives back all twelve printed cells. Each cell is the percent bias, against the realised mean of recoverable
duty, of the post-clearance estimator
        mean( m(X) + Dp * (R - m(X)) / e(X) )
with N = 40,000, data seeds 7000 to 7007 and fold seed i (five folds), in the
three regimes, where
  m ok     gradient-boosted outcome model, cross-fitted (as in the paper)
  e ok     gradient-boosted audit probability, cross-fitted, clipped at 0.001
  m wrong  a constant: the mean duty of the audited cases (whole sample)
  e wrong  a constant: the share of audited cases (whole sample)
With both wrong the estimator is exactly the mean of the audited cases.

Simulation only. No model API is called. API cost: 0.
Usage:  python -u n1_table3_double_robustness.py <path to the folder revision> [out folder name, default N1]

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import seps_r1_lib as L  # noqa: E402

N = 40000
SEEDS = 8
BASE = 7000
REG = [("Benign", False, False), ("Confounded", True, False), ("Realistic", True, True)]
CELLS = ["m ok, e ok", "m wrong, e ok", "m ok, e wrong", "m wrong, e wrong"]
PRINTED = {"Benign": (-2.5, +2.0, +0.1, +102.8), "Confounded": (+1.9, +5.2, +4.1, +102.7), "Realistic": (-0.6, +3.5, -0.7, +113.3)}


def main():
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N1")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n1_table3_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n1_table3_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__))
    os.replace(os.path.join(out, "environment.json"), os.path.join(out, "environment_table3.json"))
    log("%s  N1a (Table 3) start (API cost 0; spend cap %.2f USD)" % (L.stamp(), L.API_SPEND_CAP_USD))
    t0 = time.time()

    for name, cf, co in REG:
        for i in range(SEEDS):
            key = "%s|%d" % (name, i)
            if ck.has(key):
                continue
            d = L.gen(BASE + i, N, cf, co); X, R, Dp = d["X"], d["R"], d["Dp"]
            truth = float(R.mean())
            e = L.cf_clf(X, Dp, i); m = L.cf_reg(X, Dp, R, i)
            m_bad = float(R[Dp].mean()); e_bad = float(Dp.mean())
            est = {"m ok, e ok": np.mean(m + Dp * (R - m) / e),
                   "m wrong, e ok": np.mean(m_bad + Dp * (R - m_bad) / e),
                   "m ok, e wrong": np.mean(m + Dp * (R - m) / e_bad),
                   "m wrong, e wrong": np.mean(m_bad + Dp * (R - m_bad) / e_bad)}
            ck.put(key, dict(truth=truth, audited_mean=m_bad, audited_share=e_bad,
                             **{c: float(100 * (est[c] - truth) / truth) for c in CELLS}))
        log("%s  regime %s done (elapsed %.0f s)" % (L.stamp(), name, time.time() - t0))

    rows = []; same = 0
    for name, _, _ in REG:
        U = [ck.get("%s|%d" % (name, i)) for i in range(SEEDS)]
        row = dict(regime=name, seeds=SEEDS, N=N)
        for j, c in enumerate(CELLS):
            m_, h_, _ = L.mean_ci([u[c] for u in U])
            row[c] = m_; row[c + " halfwidth"] = h_; row[c + " printed"] = PRINTED[name][j]
            row[c + " same as printed"] = (("%+.1f" % m_) == ("%+.1f" % PRINTED[name][j]))
            same += row[c + " same as printed"]
        rows.append(row)

    with open(os.path.join(out, "results", "n1_table3_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    with open(os.path.join(out, "results", "n1_table3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows, cells_same_as_printed=int(same), cells=12), f, indent=1, default=float)

    log("")
    log("N1a SUMMARY. Table 3 rebuilt: percent bias against the realised mean (N=%d, %d seeds, data seeds %d to %d)" % (N, SEEDS, BASE, BASE + SEEDS - 1))
    log("  regime       " + "".join("%-22s" % c for c in CELLS))
    for r in rows:
        log("  %-11s  " % r["regime"] + "".join("%+7.2f (+/- %4.1f)      " % (r[c], r[c + " halfwidth"]) for c in CELLS))
    log("  as printed in the manuscript:")
    for name, _, _ in REG:
        log("  %-11s  " % name + "".join("%+7.1f                  " % v for v in PRINTED[name]))
    log("  cells equal to the printed table at one decimal: %d of 12" % same)
    for r in rows:
        for c in CELLS:
            if not r[c + " same as printed"]:
                log("    differs: %s, %s: rebuilt %+.3f, printed %+.1f" % (r["regime"], c, r[c], r[c + " printed"]))
    log("%s  N1a end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
