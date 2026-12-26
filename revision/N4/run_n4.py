"""N4: other functional forms for the fraud model and the duty model.

Question: do the results depend on the particular form of the generator?
Five forms, realistic regime (hidden officer information and blind band on):
  archived     the archived generator (logit fraud model, lognormal duty)
  probit       fraud probability = Phi(index / 1.702) instead of logistic(index)
  interaction  the fraud index gains + 0.5 * x_val * x_imp
  correlated   the three features have pairwise correlation 0.5
  heavytail    duty noise is Student t with 3 degrees of freedom, scaled to
               the archived standard deviation (0.9)
So that the forms are compared at the same operating point, the intercepts a
form shifts are re-solved to the archived population values on a fixed
reference sample of 4 million draws: the fraud intercept (prevalence) for
probit, interaction and correlated; the two audit intercepts (clearance
inspection rate, post-clearance audit rate) for correlated. The solved
intercepts are rounded to 3 decimals and those rounded values are used.

For each form, 12 seeds, the archived protocols:
  A  N=60,000, data seeds 3000+i, fold seed i: operating points and the
     identification ladder (paper1_backbone.py, block B);
  B  N=60,000, data seeds 4000+i, split seed 10+i: top-5% capture and uplift (block C);
  C  N=40,000, data seeds 9000+i, split seed 100+i: conformal coverage (paper1_coverage.py, part A).

Simulation only. No model API is called. API cost: 0.
Usage:  python -u run_n4.py <path to the folder revision> [out folder name, default N4]

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import seps_r1_lib as L  # noqa: E402

SEEDS = 12
N = 60000
N_CONF = 40000
SMOKE = bool(os.environ.get("SEPS_SMOKE"))          # smoke test of the code path only
if SMOKE:
    SEEDS, N, N_CONF = 2, 8000, 8000
FORMS = ["archived", "probit", "interaction", "correlated", "heavytail"]
RESOLVE = {"archived": (), "probit": ("a_f",), "interaction": ("a_f",), "correlated": ("a_f", "a_c", "a_p"), "heavytail": ()}
REF_CHUNKS, REF_CHUNK, REF_SEED = 4, 1_000_000, 700000
if SMOKE:
    REF_CHUNKS, REF_CHUNK = 1, 200_000
PROBIT_SCALE = 1.702


def bisect(fun, target, lo, hi, n=80):
    """fun is increasing in its argument."""
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        if fun(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def reference(form, **kw):
    """Indices of the three models on the reference sample, for one form."""
    f, c, p, cold = [], [], [], []
    for j in range(REF_CHUNKS):
        d = L.gen(REF_SEED + j, REF_CHUNK, True, True, form=form, **kw)
        f.append(d["index_f"]); c.append(d["index_c"]); p.append(d["index_p"]); cold.append(d["cold"])
    return np.concatenate(f), np.concatenate(c), np.concatenate(p), np.concatenate(cold)


def rates(form, f, c, p, cold):
    prev = float(np.mean(ndtr(f / PROBIT_SCALE) if form == "probit" else L.sig(f)))
    insp = float(np.mean(np.where(cold, 0.0, L.sig(c))))
    aud = float(np.mean(L.sig(p)))
    return prev, insp, aud


def calibrate(log):
    f0, c0, p0, cold0 = reference("archived")
    t_prev, t_insp, t_aud = rates("archived", f0, c0, p0, cold0)
    log("reference sample: %d draws (seeds %d to %d). Archived population values on it: prevalence %.5f, clearance inspection rate %.5f, post-clearance audit rate %.5f"
        % (REF_CHUNKS * REF_CHUNK, REF_SEED, REF_SEED + REF_CHUNKS - 1, t_prev, t_insp, t_aud))
    cal = {}
    for form in FORMS:
        kw = dict(a_f=L.AF, a_c=L.AC, a_p=L.AP)
        if RESOLVE[form]:
            f, c, p, cold = reference(form)
            if "a_f" in RESOLVE[form]:
                link = (lambda v: ndtr(v / PROBIT_SCALE)) if form == "probit" else L.sig
                kw["a_f"] = round(bisect(lambda a: float(np.mean(link(f - L.AF + a))), t_prev, -30.0, 10.0), 3)
            if "a_c" in RESOLVE[form]:
                kw["a_c"] = round(bisect(lambda a: float(np.mean(np.where(cold, 0.0, L.sig(c - L.AC + a)))), t_insp, -30.0, 10.0), 3)
            if "a_p" in RESOLVE[form]:
                kw["a_p"] = round(bisect(lambda a: float(np.mean(L.sig(p - L.AP + a))), t_aud, -30.0, 10.0), 3)
        f, c, p, cold = reference(form, **kw)                    # implied values with the rounded intercepts
        prev, insp, aud = rates(form, f, c, p, cold)
        cal[form] = dict(kw=kw, resolved=list(RESOLVE[form]), prevalence=prev, inspection_rate=insp, audit_rate=aud,
                         band_share=float(cold.mean()))
        log("form %-11s a_f %+.3f  a_c %+.3f  a_p %+.3f  (re-solved: %s)  implied prevalence %.5f  inspection %.5f  audit %.5f"
            % (form, kw["a_f"], kw["a_c"], kw["a_p"], ", ".join(RESOLVE[form]) or "none", prev, insp, aud))
    return dict(targets=dict(prevalence=t_prev, inspection_rate=t_insp, audit_rate=t_aud), forms=cal)


def main():
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N4")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n4_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n4_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__))
    log("%s  N4 start (API cost 0; spend cap %.2f USD)" % (L.stamp(), L.API_SPEND_CAP_USD))
    if SMOKE:
        log("SMOKE TEST: reduced sample sizes and seeds. These numbers are NOT results.")
    t0 = time.time()

    if not ck.has("calibration"):
        ck.put("calibration", calibrate(log))
    cal = ck.get("calibration")
    with open(os.path.join(out, "results", "n4_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=1)

    for form in FORMS:
        kw = cal["forms"][form]["kw"]
        for i in range(SEEDS):
            key = "%s|A|%d" % (form, i)
            if not ck.has(key):
                d = L.gen(3000 + i, N, True, True, form=form, **kw)
                R, Dc, Dp, cold, fraud, raw = d["R"], d["Dc"], d["Dp"], d["cold"], d["fraud"], d["R_nocap"]
                v = L.ladder_seed(d, i)
                v.update(prevalence_pct=float(100 * fraud.mean()), inspection_pct=float(100 * Dc.mean()),
                         hit_pct=float(100 * fraud[Dc].mean()), audit_pct=float(100 * Dp.mean()),
                         band_share_pct=float(100 * cold.mean()), band_duty_share_pct=float(100 * R[cold].sum() / R.sum()),
                         band_fraud_share_pct=float(100 * fraud[cold].sum() / fraud.sum()),
                         gini=float(L.gini(R[R > 0])), cap_binds_pct=float(100 * (raw[fraud] > L.RCAP).mean()),
                         duty_removed_pct=float(100 * (1 - R.sum() / raw.sum())))
                ck.put(key, v)
            key = "%s|B|%d" % (form, i)
            if not ck.has(key):
                d = L.gen(4000 + i, N, True, True, form=form, **kw)
                ck.put(key, L.uplift_seed(d, i, ks=(0.05,)))
            key = "%s|C|%d" % (form, i)
            if not ck.has(key):
                d = L.gen(9000 + i, N_CONF, True, True, form=form, **kw)
                ck.put(key, L.conformal_a_seed(d, i))
        log("%s  form %s done (elapsed %.0f s)" % (L.stamp(), form, time.time() - t0))

    rows = []
    for form in FORMS:
        A = [ck.get("%s|A|%d" % (form, i)) for i in range(SEEDS)]
        B = [ck.get("%s|B|%d" % (form, i)) for i in range(SEEDS)]
        C = [ck.get("%s|C|%d" % (form, i)) for i in range(SEEDS)]
        kw = cal["forms"][form]["kw"]
        row = dict(form=form, a_f=kw["a_f"], a_c=kw["a_c"], a_p=kw["a_p"], seeds=SEEDS)
        for k in ("prevalence_pct", "inspection_pct", "hit_pct", "audit_pct", "band_share_pct", "band_duty_share_pct",
                  "band_fraud_share_pct", "gini", "cap_binds_pct", "duty_removed_pct", "truth"):
            row[k] = float(np.mean([a[k] for a in A]))
        for k in ("naive", "ipw_clr", "aipw_clr", "design"):
            m, h, _ = L.mean_ci([a[k] for a in A])
            row[k + "_mean"] = m; row[k + "_halfwidth"] = h
        row["design_min"] = min(a["design"] for a in A); row["design_max"] = max(a["design"] for a in A)
        row["design_se_pct"] = float(np.mean([100 * a["design_se"] / a["truth"] for a in A]))
        row["design_cover95_sample"] = sum(bool(a["design_est"] - 1.96 * a["design_se"] <= a["truth"] <= a["design_est"] + 1.96 * a["design_se"]) for a in A)
        gs = [a["gstar_clr"] for a in A if a["gstar_clr"] is not None]
        row["gstar_median"] = float(np.median(gs)) if gs else None
        row["gstar_min"] = min(gs) if gs else None; row["gstar_max"] = max(gs) if gs else None
        row["gstar_found"] = len(gs)
        row["manski_lo_mean"] = float(np.mean([a["manski_lo"] for a in A]))
        u_m, u_h, _ = L.mean_ci([b["uplift_05"] for b in B])
        row.update(cap_clr_05=float(np.mean([b["cap_clr_05"] for b in B])), cap_design_05=float(np.mean([b["cap_design_05"] for b in B])),
                   uplift_05_mean=u_m, uplift_05_halfwidth=u_h,
                   uplift_05_min=min(b["uplift_05"] for b in B), uplift_05_max=max(b["uplift_05"] for b in B),
                   mond_band_cov=L.nanmean([c["mond_pca_cold"] for c in C]), mond_out_cov=L.nanmean([c["mond_pca_non"] for c in C]),
                   mond_band_ncal=float(np.mean([c["mond_pca_ncold"] for c in C])),
                   marg_w_band_cov=L.nanmean([c["marg_pca_w_cold"] for c in C]),
                   marg_clr_all_cov=L.nanmean([c["marg_clr_marg"] for c in C]), marg_clr_band_cov=L.nanmean([c["marg_clr_cold"] for c in C]))
        rows.append(row)

    with open(os.path.join(out, "results", "n4_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else ("" if v is None else v)) for k, v in r.items()})
    with open(os.path.join(out, "results", "n4_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(calibration=cal, rows=rows), f, indent=1, default=float)

    log("")
    log("N4 SUMMARY (realistic regime, %d seeds per form; +/- is 1.96 x SD / sqrt(seeds))" % SEEDS)
    log("Operating points (means over seeds, N=%d)" % N)
    log("  form         prevalence%  inspection%  hit%   audit%  band share%  band duty share%  cap binds% of fraud cases  Gini")
    for r in rows:
        log("  %-11s  %6.2f       %6.2f     %5.2f  %6.2f   %6.2f       %6.1f            %6.2f                   %.3f"
            % (r["form"], r["prevalence_pct"], r["inspection_pct"], r["hit_pct"], r["audit_pct"], r["band_share_pct"],
               r["band_duty_share_pct"], r["cap_binds_pct"], r["gini"]))
    log("Estimator bias, percent of the realised mean")
    log("  form         naive    clearance IPW  clearance AIPW  design mean+/-hw [min, max]      SE%   95% cover  Gamma* median [min-max]  Manski lower%")
    for r in rows:
        g = ("%.2f [%.2f-%.2f]" % (r["gstar_median"], r["gstar_min"], r["gstar_max"])) if r["gstar_found"] else "above grid"
        log("  %-11s  %+7.1f  %+7.1f        %+7.1f         %+5.1f +/- %4.1f [%+5.1f, %+5.1f]  %5.1f   %2d/%d     %-22s  %+6.1f"
            % (r["form"], r["naive_mean"], r["ipw_clr_mean"], r["aipw_clr_mean"], r["design_mean"], r["design_halfwidth"],
               r["design_min"], r["design_max"], r["design_se_pct"], r["design_cover95_sample"], SEEDS, g, r["manski_lo_mean"]))
    log("Targeting (top 5%) and conformal coverage (nominal 90%)")
    log("  form         clearance cap%  design cap%  uplift% mean+/-hw [min, max]     band cover% / outside% (within strata)   marginal clearance: all% / band%")
    for r in rows:
        log("  %-11s  %7.1f       %7.1f      %+6.1f +/- %4.1f [%+6.1f, %+6.1f]   %5.1f / %5.1f                           %5.1f / %5.1f"
            % (r["form"], r["cap_clr_05"], r["cap_design_05"], r["uplift_05_mean"], r["uplift_05_halfwidth"], r["uplift_05_min"],
               r["uplift_05_max"], r["mond_band_cov"], r["mond_out_cov"], r["marg_clr_all_cov"], r["marg_clr_band_cov"]))
    log("%s  N4 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
