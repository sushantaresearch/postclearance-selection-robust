"""N10: the band rule of Proposition 6 over eight audit cycles. See Section 6.8
of the paper. Uses the functions of N7 unchanged.

Simulation only. No model API is called. API cost: 0.
Usage:  python -u run_n10.py <path to the folder revision>
Finished units are kept in results/n10_units.jsonl; a re-run skips them.
Made by AI (Claude, model Opus 5.6) on 25 Dec 2026.
"""
import csv, json, os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

RUNS = os.path.abspath(sys.argv[1]); HERE = os.path.join(RUNS, "N10")
sys.path.insert(0, os.path.join(RUNS, "lib")); sys.path.insert(0, os.path.join(RUNS, "N7"))
import seps_r1_lib as L          # noqa: E402
import run_n7 as N7              # noqa: E402

BSTAR = 0.0751                   # N9/logs/prop6_seeded_with_band_rates, PART 3
RATES = {"band_only": (BSTAR, 0.0), "band_plus": (BSTAR, 0.005)}   # (inside, outside) the band, below the cut
CAPS = (0.05, 0.02)


def select_band(score, cold, kappa, f_in, f_out, u):
    n = len(score); f = np.where(cold, f_in, f_out); order = np.argsort(-score, kind="stable")
    # expected audits when the k highest scores are audited for certain
    expect = np.arange(1, n + 1) + (f.sum() - np.cumsum(f[order]))
    k = int(np.searchsorted(expect, kappa * n + 1e-9, side="right"))
    top = np.zeros(n, bool); top[order[:k]] = True
    return top | (u < f), np.where(top, 1.0, f), top


def measure(d, score, D, pi, kappa):
    m = N7.measure(d, score, D, pi, kappa); X, R, cold = d["X"], d["R"], d["cold"]
    phi = score + np.where(D, (R - score) / np.where(pi > 0, pi, 1.0), 0.0)
    m["err_out_pct"] = 100 * float((phi[~cold].mean() - R[~cold].mean()) / R[~cold].mean())
    if np.any(pi[~cold] == 0):      # no design-based interval for the total when some probability is zero
        m["cover95"] = None
    if np.any(pi[cold] == 0):
        m["cover95_band"] = None
    return m


def run_rep(rep, kappa):
    d0 = L.gen(50000 + 100 * rep, N7.N, True, True)
    m_clr = HGBR(**L.RK).fit(d0["X"][d0["Dc"]], d0["R"][d0["Dc"]])
    pol = ["check_floor_0.005"] + list(RATES)
    pools = {p: ([], []) for p in pol}; models = {p: m_clr for p in pol}; out = {p: [] for p in ["check_status_quo"] + pol}
    for t in range(1, N7.CYCLES + 1):
        d = L.gen(50000 + 100 * rep + t, N7.N, True, True); X, R = d["X"], d["R"]
        u = np.random.default_rng(60000 + 100 * rep + t).random(N7.N)
        s0 = m_clr.predict(X); D, pi, _ = N7.select(s0, kappa, 0.0, u)
        out["check_status_quo"].append(measure(d, s0, D, pi, kappa))
        for p in pol:
            s = models[p].predict(X)
            D, pi, _ = N7.select(s, kappa, 0.005, u) if p.startswith("check") else select_band(s, d["cold"], kappa, *RATES[p], u)
            out[p].append(measure(d, s, D, pi, kappa))
            pools[p][0].append(X[D]); pools[p][1].append(R[D])
            Xp = np.concatenate(pools[p][0]); Rp = np.concatenate(pools[p][1])
            if len(Rp) > 20:
                models[p] = HGBR(**L.RK).fit(Xp, Rp)
    return out


def main():
    for s in ("results", "logs"):
        os.makedirs(os.path.join(HERE, s), exist_ok=True)
    log = L.Log(os.path.join(HERE, "logs", "n10_log.txt")); ck = L.Checkpoint(os.path.join(HERE, "results", "n10_units.jsonl"))
    L.write_environment(HERE, os.path.join(HERE, "run_n10.py")); t0 = time.time()
    log("%s  N10 start (API cost 0)" % L.stamp())
    for kappa in CAPS:
        for rep in range(N7.REPS):
            key = "k%.3f|rep%d" % (kappa, rep)
            if not ck.has(key):
                ck.put(key, run_rep(rep, kappa))
        log("%s  capacity %.3f done (elapsed %.0f s)" % (L.stamp(), kappa, time.time() - t0))
    old = {}
    for line in open(os.path.join(RUNS, "N7", "results", "n7_units.jsonl"), encoding="utf-8"):
        j = json.loads(line); old[j["key"]] = j["value"]
    worst = 0.0
    for kappa in CAPS:
        for rep in range(N7.REPS):
            key = "k%.3f|rep%d" % (kappa, rep)
            for a, b in (("check_status_quo", "status_quo"), ("check_floor_0.005", "floor_0.005")):
                for t in range(N7.CYCLES):
                    for f in ("capture_pct", "est", "err_band_pct"):
                        worst = max(worst, abs(ck.get(key)[a][t][f] - old[key][b][t][f]))
    log("check: status quo and 0.5%% flat rate against N7, largest difference %.3e" % worst)

    def rows(kappa, name, reps, late=slice(1, None)):
        g = lambda f: np.array([[np.nan if u.get(f) is None else float(u[f]) for u in r[name]] for r in reps], float)
        cap, err, eb = g("capture_pct"), g("err_pct"), g("err_band_pct")
        est, tru = g("est").mean(1), g("truth").mean(1); eo = g("err_out_pct") if "err_out_pct" in reps[0][name][0] else np.full_like(cap, np.nan)
        cm = lambda a: L.mean_ci(a.mean(1).tolist())[:2]
        cv = g("cover95")[:, late]; cb = g("cover95_band")[:, late]
        e_m, e_h = cm(err[:, late]); b_m, b_h = cm(eb[:, late])
        return dict(capacity=kappa, policy=name, reps=len(reps), capture_cycle1=cap[:, 0].mean(), capture_late_mean=cap[:, late].mean(),
                    capture_late_halfwidth=cm(cap[:, late])[1], capture_last=cap[:, -1].mean(), err_late_mean=e_m, err_late_halfwidth=e_h,
                    err_late_rmse=float(np.sqrt((err[:, late] ** 2).mean())), pooled_err_rmse=float(np.sqrt(np.mean((100 * (est - tru) / tru) ** 2))),
                    err_band_late_mean=b_m, err_band_late_halfwidth=b_h, err_band_late_rmse=float(np.sqrt((eb[:, late] ** 2).mean())),
                    err_out_late_mean=float(np.mean(eo[:, late])) if np.isfinite(eo).any() else None,
                    cover95_late=None if np.isnan(cv).all() else int(np.nansum(cv)), cover95_late_of=int(np.isfinite(cv).sum()),
                    cover95_band_late=None if np.isnan(cb).all() else int(np.nansum(cb)), cover95_band_late_of=int(np.isfinite(cb).sum()),
                    audited_mean=g("n_audited")[:, late].mean(), audited_min=g("n_audited").min(), audited_max=g("n_audited").max(),
                    band_share_of_audits_late=g("band_share_of_audits_pct")[:, late].mean(),
                    score_capture_last=g("score_capture_pct")[:, -1].mean())
    summ, cyc = [], []
    for kappa in CAPS:
        reps = [ck.get("k%.3f|rep%d" % (kappa, r)) for r in range(N7.REPS)]; o = [old["k%.3f|rep%d" % (kappa, r)] for r in range(N7.REPS)]
        for name in list(o[0]):
            summ.append(rows(kappa, name, o))
        for name in RATES:
            summ.append(rows(kappa, name, reps))
            for t in range(N7.CYCLES):
                q = [r[name][t] for r in reps]
                cyc.append(dict(capacity=kappa, policy=name, cycle=t + 1, capture_mean=np.mean([x["capture_pct"] for x in q]), err_mean=np.mean([x["err_pct"] for x in q]),
                                err_rmse=np.sqrt(np.mean([x["err_pct"] ** 2 for x in q])), err_band_mean=np.mean([x["err_band_pct"] for x in q]),
                                err_out_mean=np.mean([x["err_out_pct"] for x in q]), score_capture_mean=np.mean([x["score_capture_pct"] for x in q]),
                                band_share_of_audits=np.mean([x["band_share_of_audits_pct"] for x in q])))
    for nm, rr in (("n10_summary.csv", summ), ("n10_by_cycle.csv", cyc)):
        with open(os.path.join(HERE, "results", nm), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0])); w.writeheader()
            for r in rr:
                w.writerow({k: ("" if v is None else "%.10g" % v if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    for r in summ:
        log("  k%.2f %-14s capture c1 %.1f late %.1f last %.1f | total err %+.1f +/- %.1f rmse %.1f pooled %.1f cover %s/%d | band err %+.1f +/- %.1f rmse %.1f cover %s/%d | outside err %s | audits %.0f (%d to %d) band share %.1f"
            % (r["capacity"], r["policy"], r["capture_cycle1"], r["capture_late_mean"], r["capture_last"], r["err_late_mean"], r["err_late_halfwidth"], r["err_late_rmse"], r["pooled_err_rmse"],
               r["cover95_late"], r["cover95_late_of"], r["err_band_late_mean"], r["err_band_late_halfwidth"], r["err_band_late_rmse"], r["cover95_band_late"], r["cover95_band_late_of"],
               "n/a" if r["err_out_late_mean"] is None else "%+.1f" % r["err_out_late_mean"], r["audited_mean"], r["audited_min"], r["audited_max"], r["band_share_of_audits_late"]))
    log("%s  N10 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
