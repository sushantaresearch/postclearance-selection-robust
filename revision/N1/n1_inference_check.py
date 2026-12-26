"""N1c: the 30-seed check of the standard error and the confidence interval.

The manuscript (Section 5.2) reports a separate run of 30 seeds at N = 40,000:
the standard error from the influence function, divided by the spread of the
estimate across the 30 replicates (ratio 1.04 to 1.09), and how often the
interval contains the true value. The cell that made it was not kept, so this
script rebuilds it and reports every reading of those two quantities:

  ratio A   mean standard error / SD of the 30 estimates
            (spread of the estimate itself; the target is the population mean)
  ratio B   mean standard error / SD of the 30 errors (estimate minus the mean
            duty realised in that replicate)
  coverage  of the realised mean of each replicate, and of the population mean,
            by the 90% and the 95% interval

The population mean E[R] of each regime comes from 40 million simulated draws.
The design estimator, its nuisances and folds are those of the paper (five
folds, fold seed i, clip 0.001).

Simulation only. No model API is called. API cost: 0.
Usage:  python -u n1_inference_check.py <path to the folder revision> <seed base> [out folder name, default N1]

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
SEEDS = 30
REG = [("Benign", False, False), ("Confounded", True, False), ("Realistic", True, True)]
PRINTED_RATIO = {"Benign": 1.09, "Confounded": 1.04, "Realistic": 1.06}     # ratios printed in the first version


def main():
    runs = os.path.abspath(sys.argv[1])
    base = int(sys.argv[2])
    out = os.path.join(runs, sys.argv[3] if len(sys.argv) > 3 else "N1")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n1_inference_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n1_inference_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__), extra=dict(seed_base=base))
    os.replace(os.path.join(out, "environment.json"), os.path.join(out, "environment_inference.json"))
    log("%s  N1c (30-seed inference check) start, seed base %d (API cost 0; spend cap %.2f USD)" % (L.stamp(), base, L.API_SPEND_CAP_USD))
    t0 = time.time()

    rows = []
    for name, cf, co in REG:
        key = "pop|%s" % name
        if not ck.has(key):
            m, se, n = L.pop_mean_R(cf, co)
            ck.put(key, dict(mean=m, se=se, draws=n))
        theta = ck.get(key)["mean"]
        for i in range(SEEDS):
            key = "%d|%s|%d" % (base, name, i)
            if not ck.has(key):
                d = L.gen(base + i, N, cf, co)
                est, se, _, _ = L.design_aipw(d["X"], d["R"], d["Dp"], i)
                ck.put(key, dict(est=est, se=se, truth=float(d["R"].mean())))
        U = [ck.get("%d|%s|%d" % (base, name, i)) for i in range(SEEDS)]
        est = np.array([u["est"] for u in U]); se = np.array([u["se"] for u in U]); tr = np.array([u["truth"] for u in U])
        err_s = est - tr; err_p = est - theta
        rows.append(dict(regime=name, seed_base=base, seeds=SEEDS, N=N, pop_mean=theta, pop_mean_sim_se=ck.get("pop|%s" % name)["se"],
                         mean_estimate=float(est.mean()), mean_bias_vs_pop_pct=float(100 * (est.mean() - theta) / theta),
                         mean_se=float(se.mean()), sd_estimates=float(est.std(ddof=1)), sd_errors_vs_realised=float(err_s.std(ddof=1)),
                         rmse_vs_pop=float(np.sqrt(np.mean(err_p ** 2))),
                         ratio_A_se_over_sd_estimates=float(se.mean() / est.std(ddof=1)),
                         ratio_B_se_over_sd_errors=float(se.mean() / err_s.std(ddof=1)),
                         ratio_se_over_rmse_pop=float(se.mean() / np.sqrt(np.mean(err_p ** 2))),
                         cover90_realised=int(np.sum(np.abs(err_s) <= 1.645 * se)), cover95_realised=int(np.sum(np.abs(err_s) <= 1.96 * se)),
                         cover90_pop=int(np.sum(np.abs(err_p) <= 1.645 * se)), cover95_pop=int(np.sum(np.abs(err_p) <= 1.96 * se)),
                         printed_ratio=PRINTED_RATIO[name]))
        log("%s  regime %s done (elapsed %.0f s)" % (L.stamp(), name, time.time() - t0))

    with open(os.path.join(out, "results", "n1_inference_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    with open(os.path.join(out, "results", "n1_inference_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows), f, indent=1, default=float)

    log("")
    log("N1c SUMMARY. Design estimator, N=%d, %d replicates (data seeds %d to %d, fold seed i)" % (N, SEEDS, base, base + SEEDS - 1))
    log("  regime      E[R] population  mean SE   SD of estimates  SD of errors   ratio A   ratio B   printed ratio   cover realised mean 90% / 95%   cover population mean 90% / 95%")
    for r in rows:
        log("  %-10s  %.5f          %.5f   %.5f          %.5f        %.3f     %.3f     %.2f            %2d/%d / %2d/%d                   %2d/%d / %2d/%d"
            % (r["regime"], r["pop_mean"], r["mean_se"], r["sd_estimates"], r["sd_errors_vs_realised"],
               r["ratio_A_se_over_sd_estimates"], r["ratio_B_se_over_sd_errors"], r["printed_ratio"],
               r["cover90_realised"], SEEDS, r["cover95_realised"], SEEDS, r["cover90_pop"], SEEDS, r["cover95_pop"], SEEDS))
    log("  ratio A = mean standard error / SD of the estimates; ratio B = mean standard error / SD of (estimate - realised mean).")
    log("%s  N1c end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
