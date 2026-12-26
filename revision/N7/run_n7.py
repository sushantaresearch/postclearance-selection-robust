"""N7: a multi-cycle run. Top-ranked targeting with and without a minimum audit
rate. The rules are described in Section 6.8 of the paper.

Simulation only. No model API is called. API cost: 0.
Usage:  python -u run_n7.py <path to the folder revision> [out folder name, default N7]
Finished units are kept in results/n7_units.jsonl; a re-run skips them.

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import seps_r1_lib as L  # noqa: E402

REPS = 12
N = 60000
CYCLES = 8
SMOKE = bool(os.environ.get("SEPS_SMOKE"))
if SMOKE:
    REPS, N, CYCLES = 2, 8000, 3
SETTINGS = [(0.05, [0.0, 0.005, 0.01, 0.02, 0.05]), (0.02, [0.0, 0.005, 0.01, 0.02])]


def select(score, kappa, f, u):
    """Audit the top (kappa - f)/(1 - f) share by score for certain; every other
    declaration with probability f. Returns audited flags and the audit probabilities."""
    n = len(score)
    k_top = int(round(n * (kappa - f) / (1.0 - f))) if f < kappa else 0
    top = np.zeros(n, bool)
    if k_top > 0:
        top[np.argsort(-score, kind="stable")[:k_top]] = True
    D = top | (u < f)
    pi = np.where(top, 1.0, f)
    return D, pi, top


def measure(d, score, D, pi, kappa):
    X, R, cold = d["X"], d["R"], d["cold"]
    n = len(R)
    resid = R - score
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(D, resid / np.where(pi > 0, pi, 1.0), 0.0)
        v = np.where(D, (1.0 - pi) / np.where(pi > 0, pi, 1.0) ** 2 * resid ** 2, 0.0)
    phi = score + corr
    truth = float(R.mean()); est = float(phi.mean())
    se = float(np.sqrt(v.sum()) / n)
    truth_b = float(R[cold].mean()); est_b = float(phi[cold].mean())
    se_b = float(np.sqrt(v[cold].sum()) / cold.sum())
    has_design = bool(np.any((pi > 0) & (pi < 1)))
    return dict(truth=truth, est=est, err_pct=100 * (est - truth) / truth, se_pct=100 * se / truth,
                cover95=(bool(est - 1.96 * se <= truth <= est + 1.96 * se) if has_design else None),
                truth_band=truth_b, est_band=est_b, err_band_pct=100 * (est_b - truth_b) / truth_b,
                se_band_pct=100 * se_b / truth_b,
                cover95_band=(bool(est_b - 1.96 * se_b <= truth_b <= est_b + 1.96 * se_b) if has_design else None),
                capture_pct=100 * float(R[D].sum() / R.sum()),
                score_capture_pct=100 * float(L.cap(score, R, kappa)),
                n_audited=int(D.sum()), n_audited_band=int((D & cold).sum()),
                n_audited_fraud=int((D & (R > 0)).sum()),
                band_share_of_audits_pct=100 * float((D & cold).sum() / max(1, D.sum())))


def run_rep(rep, kappa, floors, log=None):
    """One replication: cycle 0 (start-up) and CYCLES audit cycles, all policies."""
    d0 = L.gen(50000 + 100 * rep, N, True, True)
    m_clr = HGBR(**L.RK).fit(d0["X"][d0["Dc"]], d0["R"][d0["Dc"]])
    pools = {f: ([], []) for f in floors}          # audited features and duties, per policy
    models = {f: m_clr for f in floors}
    out = {"status_quo": []}
    out.update({"floor_%.3f" % f: [] for f in floors})
    for t in range(1, CYCLES + 1):
        d = L.gen(50000 + 100 * rep + t, N, True, True)
        X, R = d["X"], d["R"]
        u = np.random.default_rng(60000 + 100 * rep + t).random(N)
        # status quo: clearance-trained score, never updated
        s0 = m_clr.predict(X)
        D, pi, _ = select(s0, kappa, 0.0, u)
        out["status_quo"].append(measure(d, s0, D, pi, kappa))
        for f in floors:
            score = models[f].predict(X)
            D, pi, _ = select(score, kappa, f, u)
            out["floor_%.3f" % f].append(measure(d, score, D, pi, kappa))
            pools[f][0].append(X[D]); pools[f][1].append(R[D])
            Xp = np.concatenate(pools[f][0]); Rp = np.concatenate(pools[f][1])
            if len(Rp) > 20:
                models[f] = HGBR(**L.RK).fit(Xp, Rp)
    return out


def main():
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N7")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n7_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n7_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__))
    log("%s  N7 start (API cost 0; spend cap %.2f USD)" % (L.stamp(), L.API_SPEND_CAP_USD))
    if SMOKE:
        log("SMOKE TEST: reduced sample sizes, replications and cycles. These numbers are NOT results.")
    t0 = time.time()
    for kappa, floors in SETTINGS:
        for rep in range(REPS):
            key = "k%.3f|rep%d" % (kappa, rep)
            if not ck.has(key):
                ck.put(key, run_rep(rep, kappa, floors))
        log("%s  capacity %.3f done (elapsed %.0f s)" % (L.stamp(), kappa, time.time() - t0))

    # ---------------- summary ----------------
    by_cycle, summary, checks = [], [], []
    for kappa, floors in SETTINGS:
        reps = [ck.get("k%.3f|rep%d" % (kappa, rep)) for rep in range(REPS)]
        names = ["status_quo"] + ["floor_%.3f" % f for f in floors]
        for name in names:
            f = None if name == "status_quo" else float(name.split("_")[1])
            label = ("status quo (clearance-trained score, never updated)" if f is None else
                     "top-ranked only" if f == 0 else
                     "random selection only" if abs(f - kappa) < 1e-12 else
                     "top-ranked with minimum rate %.1f%%" % (100 * f))
            cyc = []
            for t in range(CYCLES):
                U_ = [r[name][t] for r in reps]
                cm, ch, _ = L.mean_ci([u["capture_pct"] for u in U_])
                em, eh, _ = L.mean_ci([u["err_pct"] for u in U_])
                bm, bh, _ = L.mean_ci([u["err_band_pct"] for u in U_])
                cov = [u["cover95"] for u in U_ if u["cover95"] is not None]
                row = dict(capacity=kappa, policy=name, label=label, cycle=t + 1, reps=REPS,
                           capture_mean=cm, capture_halfwidth=ch,
                           score_capture_mean=float(np.mean([u["score_capture_pct"] for u in U_])),
                           err_mean=em, err_halfwidth=eh,
                           err_rmse=float(np.sqrt(np.mean([u["err_pct"] ** 2 for u in U_]))),
                           err_band_mean=bm, err_band_halfwidth=bh,
                           err_band_rmse=float(np.sqrt(np.mean([u["err_band_pct"] ** 2 for u in U_]))),
                           se_pct_mean=float(np.mean([u["se_pct"] for u in U_])),
                           cover95=(sum(cov) if cov else None), cover95_of=(len(cov) if cov else None),
                           audited_mean=float(np.mean([u["n_audited"] for u in U_])),
                           audited_band_mean=float(np.mean([u["n_audited_band"] for u in U_])),
                           audited_fraud_mean=float(np.mean([u["n_audited_fraud"] for u in U_])),
                           band_share_of_audits=float(np.mean([u["band_share_of_audits_pct"] for u in U_])))
                by_cycle.append(row); cyc.append(row)
            late = [(r[name][t]) for r in reps for t in range(1, CYCLES)]          # cycles 2..CYCLES, all replications
            cov = [u["cover95"] for u in late if u["cover95"] is not None]
            covb = [u["cover95_band"] for u in late if u["cover95_band"] is not None]
            # per-replication means over cycles 2..CYCLES (for the half-widths)
            cap_rep = [float(np.mean([r[name][t]["capture_pct"] for t in range(1, CYCLES)])) for r in reps]
            err_rep = [float(np.mean([r[name][t]["err_pct"] for t in range(1, CYCLES)])) for r in reps]
            errb_rep = [float(np.mean([r[name][t]["err_band_pct"] for t in range(1, CYCLES)])) for r in reps]
            # estimate pooled over all cycles of a replication
            pooled = [100 * (np.mean([r[name][t]["est"] for t in range(CYCLES)]) - np.mean([r[name][t]["truth"] for t in range(CYCLES)]))
                      / np.mean([r[name][t]["truth"] for t in range(CYCLES)]) for r in reps]
            cm, ch, _ = L.mean_ci(cap_rep); em, eh, _ = L.mean_ci(err_rep); bm, bh, _ = L.mean_ci(errb_rep)
            pm, ph, _ = L.mean_ci(pooled)
            summary.append(dict(capacity=kappa, policy=name, label=label, reps=REPS, cycles=CYCLES,
                                capture_cycle1=cyc[0]["capture_mean"], capture_cycle1_halfwidth=cyc[0]["capture_halfwidth"],
                                capture_late_mean=cm, capture_late_halfwidth=ch,
                                capture_last=cyc[-1]["capture_mean"], capture_last_halfwidth=cyc[-1]["capture_halfwidth"],
                                score_capture_last=cyc[-1]["score_capture_mean"],
                                err_late_mean=em, err_late_halfwidth=eh,
                                err_late_rmse=float(np.sqrt(np.mean([u["err_pct"] ** 2 for u in late]))),
                                err_band_late_mean=bm, err_band_late_halfwidth=bh,
                                err_band_late_rmse=float(np.sqrt(np.mean([u["err_band_pct"] ** 2 for u in late]))),
                                se_pct_late_mean=float(np.mean([u["se_pct"] for u in late])),
                                cover95_late=(sum(cov) if cov else None), cover95_late_of=(len(cov) if cov else None),
                                cover95_band_late=(sum(covb) if covb else None), cover95_band_late_of=(len(covb) if covb else None),
                                pooled_err_mean=pm, pooled_err_halfwidth=ph,
                                pooled_err_rmse=float(np.sqrt(np.mean(np.square(pooled)))),
                                audited_mean=float(np.mean([u["n_audited"] for u in late])),
                                band_share_of_audits_late=float(np.mean([u["band_share_of_audits_pct"] for u in late]))))
        # checks fixed in advance
        c1 = max(abs(r["status_quo"][0]["capture_pct"] - r["floor_0.000"][0]["capture_pct"]) for r in reps)
        rnd = float(np.mean([u["capture_pct"] for r in reps for u in r["floor_%.3f" % kappa]]))
        aud = {name: float(np.mean([u["n_audited"] for r in reps for u in r[name]])) for name in names}
        checks.append(dict(capacity=kappa, cycle1_status_quo_equals_top_ranked_max_abs_diff=c1,
                           random_only_capture_mean=rnd, audited_mean_by_policy=aud, expected_audits=kappa * N))

    for name, rows in (("n7_by_cycle.csv", by_cycle), ("n7_summary.csv", summary)):
        with open(os.path.join(out, "results", name), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
            for r in rows:
                w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    with open(os.path.join(out, "results", "n7_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(N=N, reps=REPS, cycles=CYCLES, settings=SETTINGS, summary=summary, by_cycle=by_cycle, checks=checks),
                  fh, indent=1, default=float)

    log("")
    log("N7 SUMMARY (realistic regime, stationary; N=%d per cycle, %d cycles, %d replications; +/- is 1.96 x SD / sqrt(replications))" % (N, CYCLES, REPS))
    for kappa, floors in SETTINGS:
        log("capacity %.1f%% of declarations per cycle" % (100 * kappa))
        log("  policy                                      capture%%: cycle 1    cycles 2-%d       cycle %d     | estimate error%% (cycles 2-%d): mean +/- hw   RMSE   95%% cover | band: mean   RMSE | pooled over cycles: mean  RMSE | band share of audits%%" % (CYCLES, CYCLES, CYCLES))
        for s in summary:
            if s["capacity"] != kappa:
                continue
            cov = ("%d/%d" % (s["cover95_late"], s["cover95_late_of"])) if s["cover95_late"] is not None else "n/a"
            log("  %-42s  %5.1f +/- %3.1f   %5.1f +/- %3.1f   %5.1f +/- %3.1f | %+7.1f +/- %5.1f  %6.1f   %-7s | %+7.1f  %6.1f | %+6.1f  %5.1f | %5.1f"
                % (s["label"][:42], s["capture_cycle1"], s["capture_cycle1_halfwidth"], s["capture_late_mean"], s["capture_late_halfwidth"],
                   s["capture_last"], s["capture_last_halfwidth"], s["err_late_mean"], s["err_late_halfwidth"], s["err_late_rmse"], cov,
                   s["err_band_late_mean"], s["err_band_late_rmse"], s["pooled_err_mean"], s["pooled_err_rmse"], s["band_share_of_audits_late"]))
        log("  by cycle: capture% (and, in brackets, what the score would capture with the full capacity)")
        names = ["status_quo"] + ["floor_%.3f" % f for f in floors]
        for name in names:
            rows = [r for r in by_cycle if r["capacity"] == kappa and r["policy"] == name]
            log("  %-12s " % name + "  ".join("%5.1f (%5.1f)" % (r["capture_mean"], r["score_capture_mean"]) for r in rows))
        log("  by cycle: estimate error% mean (RMSE)")
        for name in names:
            rows = [r for r in by_cycle if r["capacity"] == kappa and r["policy"] == name]
            log("  %-12s " % name + "  ".join("%+6.1f (%5.1f)" % (r["err_mean"], r["err_rmse"]) for r in rows))
    log("checks fixed in advance:")
    for c in checks:
        log("  capacity %.3f: cycle 1, status quo against top-ranked only, largest difference in capture %.2e; random selection captures %.2f%% (capacity %.2f%%); expected audits %.0f, realised means %s"
            % (c["capacity"], c["cycle1_status_quo_equals_top_ranked_max_abs_diff"], c["random_only_capture_mean"], 100 * c["capacity"],
               c["expected_audits"], json.dumps({k: round(v, 1) for k, v in c["audited_mean_by_policy"].items()})))
    log("%s  N7 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
