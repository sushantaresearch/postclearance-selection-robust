"""N3: sweep of the post-clearance audit rate (realistic regime).

Question: do the results depend on the high post-clearance audit rate of the
archived simulation (about 30% of declarations)? The intercept of the audit
probability is moved so that the population audit rate is 2%, 5%, 10% and 20%;
the archived intercept (-1.2) is the fifth setting. Nothing else changes.

For each setting, 12 seeds, three blocks that follow the archived protocols:
  A  estimation, N=60,000, data seeds 3000+i, fold seed i (paper1_backbone.py, block B):
     design estimate, its bias against the realised mean, its standard error,
     95% interval coverage, the assumption-free (Manski) bounds;
  B  targeting, N=60,000, data seeds 4000+i, split seed 10+i (block C):
     share of recoverable duty captured in the top 1%, 5% and 20% by the
     clearance-trained and the post-clearance-trained score, and the uplift;
  C  conformal coverage, N=40,000, data seeds 9000+i, split seed 100+i
     (paper1_coverage.py, part A): coverage on the blind band and outside it.

Simulation only. No model API is called. API cost: 0.
Usage:  python -u run_n3.py <path to the folder revision> [out folder name, default N3]
Finished units are kept in results/n3_units.jsonl; a re-run skips them.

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

SEEDS = 12
N = 60000
N_CONF = 40000
SMOKE = bool(os.environ.get("SEPS_SMOKE"))          # smoke test of the code path only
if SMOKE:
    SEEDS, N, N_CONF = 2, 8000, 8000
TARGETS = [("02pct", 0.02), ("05pct", 0.05), ("10pct", 0.10), ("20pct", 0.20), ("archived", None)]


def main():
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N3")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n3_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n3_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__))
    log("%s  N3 start (API cost 0; spend cap %.2f USD)" % (L.stamp(), L.API_SPEND_CAP_USD))
    if SMOKE:
        log("SMOKE TEST: reduced sample sizes and seeds. These numbers are NOT results.")
    t0 = time.time()

    # settings
    settings = []
    for tag, target in TARGETS:
        ap = L.AP if target is None else round(L.solve_ap(target), 3)
        pr = L.pop_rates(ap)
        settings.append(dict(tag=tag, target=target, a_p=ap, rate=pr["overall"], rate_band=pr["band"], rate_out=pr["nonband"]))
        log("setting %-9s a_p %+.3f  population audit rate %.4f  in band %.4f  outside band %.4f" % (tag, ap, pr["overall"], pr["band"], pr["nonband"]))

    # population mean of R (does not depend on the audit rate): for coverage against the population value
    if not ck.has("pop_mean_R"):
        m, se, n = L.pop_mean_R(True, True, n_chunks=(2 if SMOKE else 40), chunk=(200_000 if SMOKE else 1_000_000))
        ck.put("pop_mean_R", dict(mean=m, se=se, draws=n))
    theta_pop = ck.get("pop_mean_R")["mean"]
    log("population E[R], realistic regime: %.6f (simulation standard error %.6f, %d draws)"
        % (theta_pop, ck.get("pop_mean_R")["se"], ck.get("pop_mean_R")["draws"]))

    for s in settings:
        tag, ap = s["tag"], s["a_p"]
        for i in range(SEEDS):
            key = "%s|A|%d" % (tag, i)
            if not ck.has(key):
                d = L.gen(3000 + i, N, True, True, a_p=ap)
                X, R, Dc, Dp = d["X"], d["R"], d["Dc"], d["Dp"]
                truth = float(R.mean())
                est, se, _, _ = L.design_aipw(X, R, Dp, i)
                obs = Dc | Dp
                lo = (R * obs).sum() / len(R); hi = (R * obs + (~obs) * L.RCAP).sum() / len(R)
                ck.put(key, dict(truth=truth, est=est, se=se, bias_pct=100 * (est - truth) / truth,
                                 se_pct=100 * se / truth,
                                 cover95_sample=bool(est - 1.96 * se <= truth <= est + 1.96 * se),
                                 cover95_pop=bool(est - 1.96 * se <= theta_pop <= est + 1.96 * se),
                                 cover90_sample=bool(est - 1.645 * se <= truth <= est + 1.645 * se),
                                 cover90_pop=bool(est - 1.645 * se <= theta_pop <= est + 1.645 * se),
                                 manski_lo_pct=100 * (lo - truth) / truth, manski_hi_pct=100 * (hi - truth) / truth,
                                 n_audited=int(Dp.sum()), rate=float(Dp.mean()),
                                 rate_band=float(Dp[d["cold"]].mean()), rate_out=float(Dp[~d["cold"]].mean()),
                                 n_audited_fraud=int((Dp & (R > 0)).sum())))
            key = "%s|B|%d" % (tag, i)
            if not ck.has(key):
                d = L.gen(4000 + i, N, True, True, a_p=ap)
                ck.put(key, L.uplift_seed(d, i, ks=(0.01, 0.05, 0.20)))
            key = "%s|C|%d" % (tag, i)
            if not ck.has(key):
                d = L.gen(9000 + i, N_CONF, True, True, a_p=ap)
                ck.put(key, L.conformal_a_seed(d, i))
        log("%s  setting %s done (elapsed %.0f s)" % (L.stamp(), tag, time.time() - t0))

    # summary
    rows = []
    for s in settings:
        tag = s["tag"]
        A = [ck.get("%s|A|%d" % (tag, i)) for i in range(SEEDS)]
        B = [ck.get("%s|B|%d" % (tag, i)) for i in range(SEEDS)]
        C = [ck.get("%s|C|%d" % (tag, i)) for i in range(SEEDS)]
        b_m, b_h, _ = L.mean_ci([a["bias_pct"] for a in A])
        row = dict(setting=tag, a_p=s["a_p"], pop_rate_pct=100 * s["rate"], pop_rate_band_pct=100 * s["rate_band"],
                   pop_rate_outside_pct=100 * s["rate_out"], seeds=SEEDS,
                   realised_rate_pct=100 * np.mean([a["rate"] for a in A]),
                   audited_mean=np.mean([a["n_audited"] for a in A]),
                   audited_fraud_mean=np.mean([a["n_audited_fraud"] for a in A]),
                   design_bias_mean=b_m, design_bias_halfwidth=b_h,
                   design_bias_min=min(a["bias_pct"] for a in A), design_bias_max=max(a["bias_pct"] for a in A),
                   se_pct_mean=np.mean([a["se_pct"] for a in A]),
                   bias_sd_across_seeds=float(np.std([a["bias_pct"] for a in A], ddof=1)),
                   cover95_sample=sum(a["cover95_sample"] for a in A), cover95_pop=sum(a["cover95_pop"] for a in A),
                   cover90_sample=sum(a["cover90_sample"] for a in A), cover90_pop=sum(a["cover90_pop"] for a in A),
                   manski_lo_mean=np.mean([a["manski_lo_pct"] for a in A]), manski_hi_mean=np.mean([a["manski_hi_pct"] for a in A]))
        for tagk in ("01", "05", "20"):
            u_m, u_h, u_n = L.mean_ci([b["uplift_" + tagk] for b in B])
            ups = [b["uplift_" + tagk] for b in B if b["uplift_" + tagk] is not None]
            row.update({"cap_clr_%s" % tagk: np.mean([b["cap_clr_" + tagk] for b in B]),
                        "cap_design_%s" % tagk: np.mean([b["cap_design_" + tagk] for b in B]),
                        "uplift_%s_mean" % tagk: u_m, "uplift_%s_halfwidth" % tagk: u_h,
                        "uplift_%s_min" % tagk: min(ups), "uplift_%s_max" % tagk: max(ups),
                        "uplift_%s_ratio_of_means" % tagk: 100 * (np.mean([b["cap_design_" + tagk] for b in B]) - np.mean([b["cap_clr_" + tagk] for b in B])) / np.mean([b["cap_clr_" + tagk] for b in B])})
        row.update(train_audited_mean=np.mean([b["n_train_dp"] for b in B]),
                   train_audited_fraud_mean=np.mean([b["n_train_dp_fraud"] for b in B]),
                   mond_band_cov=L.nanmean([c["mond_pca_cold"] for c in C]), mond_out_cov=L.nanmean([c["mond_pca_non"] for c in C]),
                   mond_band_cov_min=min(c["mond_pca_cold"] for c in C), mond_band_cov_max=max(c["mond_pca_cold"] for c in C),
                   mond_band_ncal_mean=np.mean([c["mond_pca_ncold"] for c in C]), mond_band_ncal_min=min(c["mond_pca_ncold"] for c in C),
                   marg_w_band_cov=L.nanmean([c["marg_pca_w_cold"] for c in C]),
                   marg_clr_band_cov=L.nanmean([c["marg_clr_cold"] for c in C]), marg_clr_all_cov=L.nanmean([c["marg_clr_marg"] for c in C]))
        rows.append(row)

    with open(os.path.join(out, "results", "n3_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    with open(os.path.join(out, "results", "n3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(theta_pop=ck.get("pop_mean_R"), rows=rows), f, indent=1, default=float)

    log("")
    log("N3 SUMMARY (realistic regime, %d seeds per setting; +/- is 1.96 x SD / sqrt(seeds), as in the archived scripts)" % SEEDS)
    log("A. design estimator, N=%d" % N)
    log("  setting    a_p     rate%  band%  out%   audited  bias% mean+/-hw   [min, max]        SE%   95% cover: sample  population")
    for r in rows:
        log("  %-9s %+.3f  %5.2f  %5.2f  %5.2f  %7.0f  %+6.1f +/- %4.1f  [%+6.1f, %+6.1f]  %5.1f   %2d/%d             %2d/%d"
            % (r["setting"], r["a_p"], r["pop_rate_pct"], r["pop_rate_band_pct"], r["pop_rate_outside_pct"], r["audited_mean"],
               r["design_bias_mean"], r["design_bias_halfwidth"], r["design_bias_min"], r["design_bias_max"], r["se_pct_mean"],
               r["cover95_sample"], SEEDS, r["cover95_pop"], SEEDS))
    log("B. targeting, top 5%% of declarations, N=%d (50/50 split)" % N)
    log("  setting    clearance cap%  design cap%  uplift% mean+/-hw  [min, max]       ratio of means   audited train rows (with duty>0)")
    for r in rows:
        log("  %-9s %8.1f       %8.1f     %+6.1f +/- %4.1f  [%+6.1f, %+6.1f]   %+6.1f           %6.0f (%.0f)"
            % (r["setting"], r["cap_clr_05"], r["cap_design_05"], r["uplift_05_mean"], r["uplift_05_halfwidth"],
               r["uplift_05_min"], r["uplift_05_max"], r["uplift_05_ratio_of_means"], r["train_audited_mean"], r["train_audited_fraud_mean"]))
    log("   uplift at top 1% and top 20% (mean +/- hw):")
    for r in rows:
        log("  %-9s top 1%%: %+6.1f +/- %4.1f    top 20%%: %+6.1f +/- %4.1f"
            % (r["setting"], r["uplift_01_mean"], r["uplift_01_halfwidth"], r["uplift_20_mean"], r["uplift_20_halfwidth"]))
    log("C. conformal coverage, nominal 90%%, N=%d (40/30/30 split), calibration within strata on the post-clearance arm" % N_CONF)
    log("  setting    band cover% [min, max]    outside%   band calibration points mean (min)   weighted marginal: band cover%")
    for r in rows:
        log("  %-9s %6.1f [%5.1f, %5.1f]     %6.1f     %7.0f (%d)                         %6.1f"
            % (r["setting"], r["mond_band_cov"], r["mond_band_cov_min"], r["mond_band_cov_max"], r["mond_out_cov"],
               r["mond_band_ncal_mean"], r["mond_band_ncal_min"], r["marg_w_band_cov"]))
    log("%s  N3 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
