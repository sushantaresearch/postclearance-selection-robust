"""Extra check of N9: in how many of the six replications does the overlap stress at the 5 percent audit rate have any band calibration case?

The table of paper1_coverage.py (part C) averages the coverage over the replications that have an interval and does not say how many these are.
This script repeats the calibration part with the same seeds and prints the counts and the coverage of every replication.
Usage: python extra_stress_counts.py <path to the folder revision>      Writes N9/extra_stress_counts.csv.
Made by AI (Claude, model Opus 5.6) on 26 Dec 2026.
"""
import csv, os, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
runs = os.path.abspath(sys.argv[1]); os.environ["SEPS_AP"] = "-3.440"
src = open(os.path.join(runs, "N9", "code_variants", "paper1_coverage.py"), encoding="utf-8").read().split("# PART A  Selection-valid conformal coverage table (coverage-by-stratum figure)")[0]
sys.argv = ["paper1_coverage.py"]; ns = {}; exec(compile(src, "paper1_coverage.py", "exec"), ns); gen, q1a = ns["gen"], ns["q1a"]; rows = []
for shift in (1.0, 0.0, -1.0, -2.0, -3.0, -4.0):
    for i in range(6):
        N = 20000; d = gen(7000 + i, N, cold_pca=shift); X, R, D, cold = d["X"], d["R"], d["Dp"], d["cold"]; idx = np.arange(N); np.random.default_rng(50 + i).shuffle(idx); tr, ca, te = idx[:int(.4 * N)], idx[int(.4 * N):int(.7 * N)], idx[int(.7 * N):]
        s = np.abs(R - HGBR(max_iter=120, random_state=0).fit(X[tr][D[tr]], R[tr][D[tr]]).predict(X)); k = D[ca] & cold[ca]; n = int(k.sum()); cov = 100 * float(np.mean(s[te][cold[te]] <= q1a(s[ca][k]))) if n else None
        rows.append(dict(shift=shift, replication=i, calibration_cases=n, coverage="" if cov is None else "%.10g" % cov))
    q = rows[-6:]; have = [float(r["coverage"]) for r in q if r["coverage"] != ""]; print("shift %4.1f  cases %s  with an interval %d of 6  mean coverage %.1f" % (shift, [r["calibration_cases"] for r in q], len(have), np.mean(have)))
with open(os.path.join(runs, "N9", "extra_stress_counts.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
