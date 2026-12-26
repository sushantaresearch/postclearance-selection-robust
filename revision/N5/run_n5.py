"""N5: number of cross-fitting folds, and the conformal split.

Part K. The design estimator with K = 2, 5 (archived) and 10 folds.
        Realistic regime, N=60,000, 12 seeds (data seeds 3000+i, fold seed i),
        the protocol of paper1_backbone.py block B.
Part S. The conformal split: 40/30/30 (archived), 50/25/25 and 60/20/20
        (training / calibration / test). N=40,000, data seeds 9000+i, split
        seed 100+i: coverage by stratum over 8 seeds (paper1_coverage.py part A)
        and the adaptive intervals with abstention over 6 seeds (part B).

Simulation only. No model API is called. API cost: 0.
Usage:  python -u run_n5.py <path to the folder revision> [out folder name, default N5]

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

SEEDS_K = 12
N = 60000
KS = [2, 5, 10]
N_CONF = 40000
SEEDS_A, SEEDS_B = 8, 6
SMOKE = bool(os.environ.get("SEPS_SMOKE"))          # smoke test of the code path only
if SMOKE:
    SEEDS_K, N, N_CONF, SEEDS_A, SEEDS_B = 2, 8000, 8000, 2, 2
SPLITS = [("40/30/30 (archived)", .4, .7), ("50/25/25", .5, .75), ("60/20/20", .6, .8)]


def main():
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N5")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n5_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n5_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__))
    log("%s  N5 start (API cost 0; spend cap %.2f USD)" % (L.stamp(), L.API_SPEND_CAP_USD))
    if SMOKE:
        log("SMOKE TEST: reduced sample sizes and seeds. These numbers are NOT results.")
    t0 = time.time()

    if not ck.has("pop_mean_R"):
        m, se, n = L.pop_mean_R(True, True, n_chunks=(2 if SMOKE else 40), chunk=(200_000 if SMOKE else 1_000_000))
        ck.put("pop_mean_R", dict(mean=m, se=se, draws=n))
    theta_pop = ck.get("pop_mean_R")["mean"]

    # Part K
    for K in KS:
        for i in range(SEEDS_K):
            key = "K%d|%d" % (K, i)
            if not ck.has(key):
                d = L.gen(3000 + i, N, True, True)
                X, R, Dp = d["X"], d["R"], d["Dp"]
                truth = float(R.mean())
                tt = time.time()
                est, se, e, _ = L.design_aipw(X, R, Dp, i, K=K)
                ck.put(key, dict(truth=truth, est=est, se=se, bias_pct=100 * (est - truth) / truth,
                                 se_sqrtN=float(se * np.sqrt(N)), se_pct=100 * se / truth,
                                 cover95_sample=bool(est - 1.96 * se <= truth <= est + 1.96 * se),
                                 cover95_pop=bool(est - 1.96 * se <= theta_pop <= est + 1.96 * se),
                                 e_min=float(e.min()), e_clipped=int((e <= L.EPS).sum()), fit_seconds=time.time() - tt))
        log("%s  K=%d done (elapsed %.0f s)" % (L.stamp(), K, time.time() - t0))

    # Part S
    for name, f1, f2 in SPLITS:
        for i in range(max(SEEDS_A, SEEDS_B)):
            d = None
            key = "S|%s|A|%d" % (name, i)
            if i < SEEDS_A and not ck.has(key):
                d = L.gen(9000 + i, N_CONF, True, True)
                ck.put(key, L.conformal_a_seed(d, i, f1, f2))
            key = "S|%s|B|%d" % (name, i)
            if i < SEEDS_B and not ck.has(key):
                d = d if d is not None else L.gen(9000 + i, N_CONF, True, True)
                ck.put(key, L.cqr_b_seed(d, i, f1, f2))
        log("%s  split %s done (elapsed %.0f s)" % (L.stamp(), name, time.time() - t0))

    rows_k = []
    for K in KS:
        A = [ck.get("K%d|%d" % (K, i)) for i in range(SEEDS_K)]
        b_m, b_h, _ = L.mean_ci([a["bias_pct"] for a in A])
        rows_k.append(dict(K=K, seeds=SEEDS_K, bias_mean=b_m, bias_halfwidth=b_h,
                           bias_min=min(a["bias_pct"] for a in A), bias_max=max(a["bias_pct"] for a in A),
                           se_sqrtN_mean=np.mean([a["se_sqrtN"] for a in A]), se_pct_mean=np.mean([a["se_pct"] for a in A]),
                           bias_sd_across_seeds=float(np.std([a["bias_pct"] for a in A], ddof=1)),
                           cover95_sample=sum(a["cover95_sample"] for a in A), cover95_pop=sum(a["cover95_pop"] for a in A),
                           fit_seconds_mean=np.mean([a["fit_seconds"] for a in A])))
    rows_s = []
    for name, f1, f2 in SPLITS:
        A = [ck.get("S|%s|A|%d" % (name, i)) for i in range(SEEDS_A)]
        B = [ck.get("S|%s|B|%d" % (name, i)) for i in range(SEEDS_B)]
        rows_s.append(dict(split=name, seeds_a=SEEDS_A, seeds_b=SEEDS_B,
                           marg_clr_all=L.nanmean([a["marg_clr_marg"] for a in A]), marg_clr_band=L.nanmean([a["marg_clr_cold"] for a in A]),
                           marg_w_all=L.nanmean([a["marg_pca_w_marg"] for a in A]), marg_w_band=L.nanmean([a["marg_pca_w_cold"] for a in A]),
                           mond_all=L.nanmean([a["mond_pca_marg"] for a in A]), mond_band=L.nanmean([a["mond_pca_cold"] for a in A]),
                           mond_out=L.nanmean([a["mond_pca_non"] for a in A]),
                           mond_band_min=min(a["mond_pca_cold"] for a in A), mond_band_max=max(a["mond_pca_cold"] for a in A),
                           mond_band_ncal=np.mean([a["mond_pca_ncold"] for a in A]),
                           mond_clr_band_ncal=np.mean([a["mond_clr_ncold"] for a in A]),
                           n_train_audited=np.mean([a["n_train_dp"] for a in A]), n_test=np.mean([a["n_test"] for a in A]),
                           cqr_band=np.mean([b["cov_cold"] for b in B]), cqr_out=np.mean([b["cov_non"] for b in B]),
                           cqr_all=np.mean([b["cov_marg"] for b in B]), cqr_median_width=np.mean([b["med_width"] for b in B]),
                           defer10_duty=np.mean([b["defer_duty_090"] for b in B]), defer30_duty=np.mean([b["defer_duty_070"] for b in B]),
                           mae_auto_all=np.mean([b["mae_100"] for b in B]), mae_auto_90=np.mean([b["mae_090"] for b in B])))

    for name, rows in (("n5_summary_K.csv", rows_k), ("n5_summary_splits.csv", rows_s)):
        with open(os.path.join(out, "results", name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
            for r in rows:
                w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    with open(os.path.join(out, "results", "n5_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(theta_pop=ck.get("pop_mean_R"), folds=rows_k, splits=rows_s), f, indent=1, default=float)

    log("")
    log("N5 SUMMARY")
    log("Part K. design estimator, realistic regime, N=%d, %d seeds (+/- is 1.96 x SD / sqrt(seeds))" % (N, SEEDS_K))
    log("   K   bias% mean+/-hw  [min, max]        SE x sqrt(N)  SE%   95% cover: sample  population   seconds per seed")
    for r in rows_k:
        log("  %2d   %+6.1f +/- %4.1f [%+6.1f, %+6.1f]   %6.2f      %5.1f   %2d/%d             %2d/%d        %6.1f"
            % (r["K"], r["bias_mean"], r["bias_halfwidth"], r["bias_min"], r["bias_max"], r["se_sqrtN_mean"], r["se_pct_mean"],
               r["cover95_sample"], SEEDS_K, r["cover95_pop"], SEEDS_K, r["fit_seconds_mean"]))
    log("Part S. conformal split, realistic regime, N=%d, nominal 90%%; coverage in %%" % N_CONF)
    log("  split                 marginal clearance: all / band   weighted marginal: band   within strata: band [min, max] / outside   band cal. points")
    for r in rows_s:
        log("  %-20s  %5.1f / %5.1f                    %5.1f                     %5.1f [%5.1f, %5.1f] / %5.1f              %5.0f"
            % (r["split"], r["marg_clr_all"], r["marg_clr_band"], r["marg_w_band"], r["mond_band"], r["mond_band_min"], r["mond_band_max"],
               r["mond_out"], r["mond_band_ncal"]))
    log("  split                 adaptive intervals: band / outside / all   median width   duty% in deferred set: defer 10% / defer 30%")
    for r in rows_s:
        log("  %-20s  %5.1f / %5.1f / %5.1f                       %6.2f         %5.1f / %5.1f"
            % (r["split"], r["cqr_band"], r["cqr_out"], r["cqr_all"], r["cqr_median_width"], r["defer10_duty"], r["defer30_duty"]))
    log("%s  N5 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
