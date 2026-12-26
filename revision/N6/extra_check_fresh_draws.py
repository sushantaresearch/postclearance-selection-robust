"""Extra check of N6 (not in the paper): is the design estimator biased on file A at the 5 percent audit rate?

In the N6 replications the errors at 5 percent have the same (negative) sign. The replications of one file share
their audit draws, so one unlucky set of draws can do this. This script takes fresh draws (seeds that N6 did not
use) on file A with the neutral band and prints the mean error
  (a) with the known audit probability and no outcome model, 4,000 draws;
  (b) with the known audit probability and the cross-fitted outcome model of N6, 33 draws.
Decided after the N6 results had been seen. Made by AI (Claude, model Opus 5.6) on 25 Dec 2026.

Usage: python extra_check_fresh_draws.py <path to the folder revision> <folder with the two public files>
"""
import os, sys, numpy as np
runs, data = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
here = os.path.join(runs, "N6", "run_n6.py")
src = open(here, encoding="utf-8").read().split("def unit(P")[0]      # loaders, bands and settings of N6
sys.argv = ["run_n6.py", runs, data]
ns = {"__name__": "n6_head", "__file__": here}
exec(compile(src, here, "exec"), ns)
L, HGBR, KFold = ns["L"], ns["HGBR"], ns["KFold"]
P = ns["load"]("A"); band = ns["bands"](P["hs6"], P["R"])["neutral"]; R = P["R"]; N = len(R); T = R.mean()
xv, xi = np.nan_to_num(P["xv"]), P["xi"]; linp = 0.5 * xv + 0.4 * xi + 1.0 * band
X = np.column_stack([P["xv"], xi] + P["num"] + [band.astype(float)] + P["cat"]); nc = len(P["cat"])
kc = dict(categorical_features=list(range(X.shape[1] - nc, X.shape[1])), **L.RK)
ep = L.sig(ns["solve"](linp, np.ones(N), 0.05) + linp)

def one(seed, model):
    g = np.random.default_rng(seed); D = g.random(N) < ep; m = np.zeros(N)
    if model:
        for tr, te in KFold(5, shuffle=True, random_state=seed % 1000).split(X):
            k = D[tr]; m[te] = HGBR(**kc).fit(X[tr][k], R[tr][k]).predict(X[te])
    return 100 * (np.mean(m + D * (R - m) / ep) - T) / T

for label, first, n, model in (("no outcome model", 900000, 4000, False), ("cross-fitted outcome model", 910000, 33, True)):
    e = np.array([one(first + i, model) for i in range(n)])
    print("known audit probability, %s, %d draws: mean error %+.2f +/- %.2f percent, median %+.2f, sd %.2f"
          % (label, n, e.mean(), 1.96 * e.std(ddof=1) / n ** 0.5, np.median(e), e.std(ddof=1)), flush=True)
