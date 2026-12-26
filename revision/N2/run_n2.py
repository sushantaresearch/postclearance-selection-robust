"""N2: sensitivity to the upper limit (cap) on recoverable duty.

The archived generator caps recoverable duty at 80 (simulation units). Here the
cap is 40, 80 (archived), 160 and no cap. For a given seed every random draw is
the same across caps; only the duty of the cases above the cap changes.

For each cap, realistic regime, 12 seeds:
  A  N=60,000, data seeds 3000+i, fold seed i (paper1_backbone.py, block B):
     mean duty, how often the cap binds, design-estimator bias, standard error,
     assumption-free (Manski) bounds (the upper bound needs a cap);
  B  N=60,000, data seeds 4000+i, split seed 10+i (block C): top-5% capture and uplift.

Simulation only. No model API is called. API cost: 0.
Usage:  python -u run_n2.py <path to the folder revision> [out folder name, default N2]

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
SMOKE = bool(os.environ.get("SEPS_SMOKE"))          # smoke test of the code path only
if SMOKE:
    SEEDS, N = 2, 8000
CAPS = [("cap40", 40.0), ("cap80_archived", 80.0), ("cap160", 160.0), ("nocap", None)]


def main():
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N2")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n2_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n2_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__))
    log("%s  N2 start (API cost 0; spend cap %.2f USD)" % (L.stamp(), L.API_SPEND_CAP_USD))
    if SMOKE:
        log("SMOKE TEST: reduced sample sizes and seeds. These numbers are NOT results.")
    t0 = time.time()

    for tag, capv in CAPS:
        for i in range(SEEDS):
            key = "%s|A|%d" % (tag, i)
            if not ck.has(key):
                d = L.gen(3000 + i, N, True, True, rcap=capv)
                X, R, Dc, Dp, fraud, raw = d["X"], d["R"], d["Dc"], d["Dp"], d["fraud"], d["R_nocap"]
                truth = float(R.mean())
                est, se, _, _ = L.design_aipw(X, R, Dp, i)
                obs = Dc | Dp
                lo = (R * obs).sum() / len(R)
                hi = ((R * obs + (~obs) * capv).sum() / len(R)) if capv is not None else None
                binds = (raw[fraud] > capv) if capv is not None else np.zeros(int(fraud.sum()), bool)
                ck.put(key, dict(truth=truth, mean_duty_given_fraud=float(R[fraud].mean()),
                                 max_duty=float(R.max()), cap_binds_share_pct=float(100 * binds.mean()),
                                 cap_binds_count=int(binds.sum()), n_fraud=int(fraud.sum()),
                                 duty_removed_pct=float(100 * (1 - R.sum() / raw.sum())),
                                 gini=float(L.gini(R[R > 0])), band_duty_share_pct=float(100 * R[d["cold"]].sum() / R.sum()),
                                 est=est, se=se, bias_pct=100 * (est - truth) / truth, se_pct=100 * se / truth,
                                 cover95_sample=bool(est - 1.96 * se <= truth <= est + 1.96 * se),
                                 manski_lo_pct=100 * (lo - truth) / truth,
                                 manski_hi_pct=(100 * (hi - truth) / truth) if hi is not None else None))
            key = "%s|B|%d" % (tag, i)
            if not ck.has(key):
                d = L.gen(4000 + i, N, True, True, rcap=capv)
                ck.put(key, L.uplift_seed(d, i, ks=(0.05,)))
        log("%s  cap %s done (elapsed %.0f s)" % (L.stamp(), tag, time.time() - t0))

    rows = []
    for tag, capv in CAPS:
        A = [ck.get("%s|A|%d" % (tag, i)) for i in range(SEEDS)]
        B = [ck.get("%s|B|%d" % (tag, i)) for i in range(SEEDS)]
        b_m, b_h, _ = L.mean_ci([a["bias_pct"] for a in A])
        u_m, u_h, _ = L.mean_ci([b["uplift_05"] for b in B])
        hi = [a["manski_hi_pct"] for a in A]
        rows.append(dict(setting=tag, cap=("none" if capv is None else capv), seeds=SEEDS,
                         mean_duty=np.mean([a["truth"] for a in A]),
                         mean_duty_given_fraud=np.mean([a["mean_duty_given_fraud"] for a in A]),
                         max_duty=max(a["max_duty"] for a in A),
                         cap_binds_share_pct=np.mean([a["cap_binds_share_pct"] for a in A]),
                         cap_binds_cases_mean=np.mean([a["cap_binds_count"] for a in A]),
                         duty_removed_pct=np.mean([a["duty_removed_pct"] for a in A]),
                         gini=np.mean([a["gini"] for a in A]),
                         band_duty_share_pct=np.mean([a["band_duty_share_pct"] for a in A]),
                         design_bias_mean=b_m, design_bias_halfwidth=b_h,
                         design_bias_min=min(a["bias_pct"] for a in A), design_bias_max=max(a["bias_pct"] for a in A),
                         se_pct_mean=np.mean([a["se_pct"] for a in A]),
                         cover95_sample=sum(a["cover95_sample"] for a in A),
                         manski_lo_mean=np.mean([a["manski_lo_pct"] for a in A]),
                         manski_hi_mean=(float(np.mean(hi)) if capv is not None else None),
                         cap_clr_05=np.mean([b["cap_clr_05"] for b in B]), cap_design_05=np.mean([b["cap_design_05"] for b in B]),
                         uplift_05_mean=u_m, uplift_05_halfwidth=u_h,
                         uplift_05_min=min(b["uplift_05"] for b in B), uplift_05_max=max(b["uplift_05"] for b in B)))

    with open(os.path.join(out, "results", "n2_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else ("" if v is None else v)) for k, v in r.items()})
    with open(os.path.join(out, "results", "n2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(rows=rows), f, indent=1, default=float)

    log("")
    log("N2 SUMMARY (realistic regime, N=%d, %d seeds per cap; +/- is 1.96 x SD / sqrt(seeds))" % (N, SEEDS))
    log("  cap            mean duty  cap binds: % of fraud cases (cases)  duty removed%  Gini   band duty share%")
    for r in rows:
        log("  %-14s %8.4f   %6.2f (%5.1f)                        %6.2f        %.3f  %5.1f"
            % (r["setting"], r["mean_duty"], r["cap_binds_share_pct"], r["cap_binds_cases_mean"], r["duty_removed_pct"], r["gini"], r["band_duty_share_pct"]))
    log("  cap            design bias% mean+/-hw [min, max]      SE%   95% cover  Manski lower%  Manski upper%")
    for r in rows:
        log("  %-14s %+6.1f +/- %4.1f [%+6.1f, %+6.1f]   %5.1f   %2d/%d     %+7.1f       %s"
            % (r["setting"], r["design_bias_mean"], r["design_bias_halfwidth"], r["design_bias_min"], r["design_bias_max"],
               r["se_pct_mean"], r["cover95_sample"], SEEDS, r["manski_lo_mean"],
               ("%+.0f" % r["manski_hi_mean"]) if r["manski_hi_mean"] is not None else "not defined (no upper limit)"))
    log("  cap            clearance cap%  design cap%  uplift% mean+/-hw [min, max]   (top 5%)")
    for r in rows:
        log("  %-14s %8.1f       %8.1f     %+6.1f +/- %4.1f [%+6.1f, %+6.1f]"
            % (r["setting"], r["cap_clr_05"], r["cap_design_05"], r["uplift_05_mean"], r["uplift_05_halfwidth"], r["uplift_05_min"], r["uplift_05_max"]))
    log("%s  N2 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
