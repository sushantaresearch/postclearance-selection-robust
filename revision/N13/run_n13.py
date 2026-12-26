"""N13: three small computations on the generator and the library. No simulation run is repeated.

A  How small the post-clearance audit probability of the generator gets (Supplement, Section S2). Its logit is
   a_p + 0.5 x_val + 0.4 x_imp (+ 1.0 on the band) with independent standard normal scores, so everything has a closed form.
B  The calibration part of the allocation rule (Proposition 6) when only a share of the audited band declarations is used
   to calibrate the interval, with the band size of the seeded allocation check.
C  Chance that a training fold holds 20 audited declarations or fewer. Only then would the outcome model of the library
   fall back to a mean that includes the fold left out.

API cost: 0.
Usage:  python -u run_n13.py <path to the folder revision>
Made by AI (Claude, model Opus 5.6) on 26 Dec 2026.
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import binom, norm

RUNS = os.path.abspath(sys.argv[1]); HERE = os.path.join(RUNS, "N13"); os.makedirs(HERE + "/results", exist_ok=True)
sig = lambda t: 1 / (1 + np.exp(-t)); logit = lambda p: np.log(p / (1 - p))
S = json.load(open(os.path.join(RUNS, "N9", "settings.json"))); sd = np.sqrt(0.5 ** 2 + 0.4 ** 2)
rows = []


def put(part, setting, quantity, value):
    rows.append(dict(part=part, setting=setting, quantity=quantity, value="%.10g" % value))


rng = np.random.default_rng(13); x = rng.normal(size=(2_000_000, 2)) @ np.array([0.5, 0.4])
for name in ("archived", "rate05", "rate02"):
    a = S[name]["a_p"]
    for where, m in (("outside", a), ("band", a + 1.0)):
        below = norm.cdf((logit(0.01) - m) / sd); inv = 1 + np.exp(-m + sd ** 2 / 2)
        put("A", name, where + ".share_below_1pct", below); put("A", name, where + ".mean_inverse", inv)
        put("A", name, where + ".share_below_clip", norm.cdf((logit(1e-3) - m) / sd))
        e = sig(m + x); assert abs(e.__lt__(0.01).mean() - below) < 2e-3 and abs((1 / e).mean() / inv - 1) < 0.02      # simulated check
nB, need, share = 13760, max(0.9 / 0.1, 1 / 0.05 - 1), 0.30          # band size and targets of N9/logs/prop6_seeded_with_band_rates
log = open(os.path.join(RUNS, "N9/logs/prop6_seeded_with_band_rates/paper1_prop6_verify.py.log")).read()
assert "n_B=%d" % nB in log and "b_conf=%.4f" % (need / nB) in log
put("B", "all audits calibrate", "b_conf", need / nB); put("B", "30 percent calibrate", "b_conf", need / nB / share)
put("B", "all audits calibrate", "b_conf_with_margin_95", need / nB + np.sqrt(np.log(20) / (2 * nB)))
put("B", "30 percent calibrate", "b_conf_with_margin_95", (need / nB + np.sqrt(np.log(20) / (2 * nB))) / share)
for N in (5000, 10000, 60000):
    for rate in (0.05, 0.02): put("C", "N=%d, rate %g" % (N, rate), "chance_of_20_or_fewer_in_training_fold", binom.cdf(20, int(0.8 * N), rate))
with open(HERE + "/results/n13_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["part", "setting", "quantity", "value"]); w.writeheader(); w.writerows(rows)
for r in rows: print(*r.values(), sep="  ")
