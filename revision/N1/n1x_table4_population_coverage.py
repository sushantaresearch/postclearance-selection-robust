"""N1x: Table 7 of the paper (Table 4 of the first version) with coverage of the population mean.

Why. The first table (paper1_consistency.py) counts how often the 95%
interval contains "truth", where truth in the code is the mean of recoverable
duty realised in that replicate. The first version called it the population
value. The standard error of the estimator is the one for the population mean,
so the interval is wide for the realised mean by construction.
This script repeats the table exactly and adds the coverage of the population
mean E[R].

Protocol: that of paper1_consistency.py (realistic regime, 20 seeds, data seeds
3000+i, fold seed i, N = 5,000 to 80,000). Its generator is copied here
unchanged, because it draws the post-clearance audits at a different point of
the random stream than the other scripts. The first four result columns must
equal the first table (N0/logs/paper1_consistency.py.log).

The population mean comes from 40 million simulated draws (library function).

Simulation only. No model API is called. API cost: 0.
Usage:  python -u n1x_table4_population_coverage.py <path to the folder revision> [out folder name, default N1]

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import csv
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import seps_r1_lib as L  # noqa: E402

SEEDS = 20
NS = [5000, 10000, 20000, 40000, 80000]
RCAP = 80.0
sig = lambda v: 1 / (1 + np.exp(-v))


def gen(seed, N, confound=True, cold_on=True):       # copied unchanged from paper1_consistency.py (commit c7950af)
    rng=np.random.default_rng(seed)
    x_val=rng.normal(0,1,N); x_hs=rng.normal(0,1,N); x_imp=rng.normal(0,1,N)
    X=np.column_stack([x_val,x_hs,x_imp]); U=rng.normal(0,1,N); Z=rng.integers(0,4,N); z=Z-1.5
    cold=((x_hs>0.4)&(x_hs<1.2)) if cold_on else np.zeros(N,bool)
    p=sig(-5.6+1.4*x_val+1.0*x_imp+1.8*cold+(0.9 if confound else 0.0)*U); fraud=rng.random(N)<p
    R=np.where(fraud,np.clip(np.exp(0.0+0.9*x_val+1.0*cold+rng.normal(0,0.9,N)),0,RCAP),0.0)
    Dp=rng.random(N)<sig(-1.2+0.5*x_val+0.4*x_imp+1.0*cold)
    return X,R,Dp


def main():
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N1")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n1x_table4_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n1x_table4_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__))
    os.replace(os.path.join(out, "environment.json"), os.path.join(out, "environment_table4_extra.json"))
    log("%s  N1x (Table 4 with population coverage) start (API cost 0; spend cap %.2f USD)" % (L.stamp(), L.API_SPEND_CAP_USD))
    t0 = time.time()
    if not ck.has("pop_mean_R"):
        m, se, n = L.pop_mean_R(True, True)
        ck.put("pop_mean_R", dict(mean=m, se=se, draws=n))
    theta = ck.get("pop_mean_R")["mean"]
    log("population E[R], realistic regime: %.6f (simulation standard error %.6f, %d draws)" % (theta, ck.get("pop_mean_R")["se"], ck.get("pop_mean_R")["draws"]))

    for N in NS:
        for i in range(SEEDS):
            key = "%d|%d" % (N, i)
            if ck.has(key):
                continue
            X, R, Dp = gen(3000 + i, N); truth = float(R.mean())
            mpca = L.cf_reg(X, Dp, R, i); epca = L.cf_clf(X, Dp, i)
            phi = mpca + Dp * (R - mpca) / epca; est = float(phi.mean())
            sd = float(phi.std(ddof=1)); se = sd / np.sqrt(N)
            ck.put(key, dict(truth=truth, est=est, sd_phi=sd, se=float(se), bias_pct=100 * (est - truth) / truth,
                             bias_pop_pct=100 * (est - theta) / theta,
                             cover95_realised=bool(est - 1.96 * se <= truth <= est + 1.96 * se),
                             cover95_pop=bool(est - 1.96 * se <= theta <= est + 1.96 * se),
                             cover90_realised=bool(est - 1.645 * se <= truth <= est + 1.645 * se),
                             cover90_pop=bool(est - 1.645 * se <= theta <= est + 1.645 * se)))
        log("%s  N=%d done (elapsed %.0f s)" % (L.stamp(), N, time.time() - t0))

    rows = []
    for N in NS:
        U = [ck.get("%d|%d" % (N, i)) for i in range(SEEDS)]
        bs = [u["bias_pct"] for u in U]; bp = [u["bias_pop_pct"] for u in U]
        est = np.array([u["est"] for u in U]); se = np.array([u["se"] for u in U]); tr = np.array([u["truth"] for u in U])
        rows.append(dict(N=N, seeds=SEEDS, bias_mean=float(np.mean(bs)), bias_halfwidth=float(1.96 * np.std(bs) / np.sqrt(SEEDS)),
                         se_sqrtN=float(np.mean([u["sd_phi"] for u in U])),
                         cover95_realised=sum(u["cover95_realised"] for u in U), cover95_pop=sum(u["cover95_pop"] for u in U),
                         cover90_realised=sum(u["cover90_realised"] for u in U), cover90_pop=sum(u["cover90_pop"] for u in U),
                         bias_vs_pop_mean=float(np.mean(bp)), bias_vs_pop_halfwidth=float(1.96 * np.std(bp) / np.sqrt(SEEDS)),
                         mean_se=float(se.mean()), sd_estimates=float(est.std(ddof=1)), sd_errors_vs_realised=float((est - tr).std(ddof=1)),
                         ratio_se_over_sd_estimates=float(se.mean() / est.std(ddof=1)),
                         ratio_se_over_sd_errors=float(se.mean() / (est - tr).std(ddof=1))))

    # the archived Table 4, read from the N0 log, for the comparison line
    arch = {}
    p = os.path.join(runs, "N0", "logs", "paper1_consistency.py.log")
    if os.path.exists(p):
        for m in re.finditer(r"(?m)^\s*(\d+)\s+([+-]?\d+\.\d)\+/-\s*(\d+\.\d)\s+(\d+\.\d\d)\s+(\d+)/(\d+)\s*$", open(p, encoding="utf-8").read()):
            arch[int(m.group(1))] = (m.group(2), m.group(3), m.group(4), m.group(5))
    same = 0
    for r in rows:
        a = arch.get(r["N"])
        r["archived_line_same"] = bool(a) and a == ("%+.1f" % r["bias_mean"], "%.1f" % r["bias_halfwidth"], "%.2f" % r["se_sqrtN"], str(r["cover95_realised"]))
        same += r["archived_line_same"]

    with open(os.path.join(out, "results", "n1x_table4_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    with open(os.path.join(out, "results", "n1x_table4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(theta_pop=ck.get("pop_mean_R"), rows=rows, archived_lines_same=int(same)), f, indent=1, default=float)

    log("")
    log("N1x SUMMARY. Table 4 protocol (realistic regime, %d seeds) with coverage of the population mean added" % SEEDS)
    log("       N   bias% vs realised mean   SE x sqrt(N)   95% covers realised mean   95% covers population mean   90%: realised / population   SE / SD(estimates)   SE / SD(errors)   same as archived Table 4")
    for r in rows:
        log("  %6d   %+6.1f +/- %4.1f          %5.2f          %2d/%d                      %2d/%d                        %2d/%d / %2d/%d                 %.2f                 %.2f              %s"
            % (r["N"], r["bias_mean"], r["bias_halfwidth"], r["se_sqrtN"], r["cover95_realised"], SEEDS, r["cover95_pop"], SEEDS,
               r["cover90_realised"], SEEDS, r["cover90_pop"], SEEDS, r["ratio_se_over_sd_estimates"], r["ratio_se_over_sd_errors"],
               "yes" if r["archived_line_same"] else "no"))
    log("  rows whose first four columns equal the archived Table 4 log: %d of %d" % (same, len(rows)))
    log("%s  N1x end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
