"""N15: the public-file test of N6 with bands chosen on the training half only, without the band indicator, and with equal numbers of labels.
See Section 6.9 and Table S14 of the paper.
The files are not distributed with this code; give the folder that holds them.
API cost: 0.
Usage:  python -u run_n15.py <path to the folder revision> <folder with the two csv files>
Finished units are kept in results/n15_units.jsonl; a re-run skips them.
Made by AI (Claude, model Opus 5.6) on 26 Dec 2026.
"""
import csv, importlib.util, os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

RUNS = os.path.abspath(sys.argv[1]); HERE = os.path.join(RUNS, "N15"); sys.path.insert(0, os.path.join(RUNS, "lib"))
import seps_r1_lib as L                      # noqa: E402
from test_point_quantile import q_exact      # noqa: E402
_s = importlib.util.spec_from_file_location("run_n6", os.path.join(RUNS, "N6", "run_n6.py")); N6 = importlib.util.module_from_spec(_s); _s.loader.exec_module(N6)
BANDS = ("neutral", "rich", "chapter")


def band_from_half(P, kind, a, limit=0.23, least=25):
    """The band rule of N6 with counts and outcomes of the half a only. The neutral band is that of N6."""
    if kind == "neutral": return N6.bands(P["hs6"], P["R"])["neutral"]
    g = P["hs6"] if kind == "rich" else np.array([h[:2] for h in P["hs6"]]); u, inv = np.unique(g, return_inverse=True); n = np.bincount(inv[a], minlength=len(u)); s = np.bincount(inv[a], P["R"][a], minlength=len(u))
    mean = np.where(n >= least, s / np.maximum(n, 1), -1.0); take, tot = [], 0
    for j in np.argsort(-mean, kind="stable"):
        if n[j] >= least and (tot + n[j]) / len(a) <= limit: take.append(j); tot += n[j]
    return np.isin(inv, take)


def unit(P, kind, rate, rep):
    R, xv, xi = P["R"], np.nan_to_num(P["xv"]), P["xi"]; N = len(R); idx = np.arange(N); np.random.default_rng(10 + rep).shuffle(idx); a, b = idx[:N // 2], idx[N // 2:]; band = band_from_half(P, kind, a)
    g = np.random.default_rng(80000 + rep); U = 0.9 * (R > 0) + g.normal(0, 1, N); z = g.integers(0, 4, N) - 1.5; uc, up = g.random(N), g.random(N)          # as in N6
    lin = 0.9 * xv + 0.5 * xi + 1.0 * U - 1.2 * z; Dc = uc < (~band) * L.sig(N6.solve(lin, ~band, 0.125) + lin); linp = 0.5 * xv + 0.4 * xi + 1.0 * band; ep = L.sig(N6.solve(linp, np.ones(N), rate) + linp); Dp = up < ep
    nc = len(P["cat"]); o = dict(band_share=float(band[b].mean()), band_outcome_share=float(R[b][band[b]].sum() / R[b].sum()), n_clr=int(Dc[a].sum()), n_des=int(Dp[a].sum()))
    def design(with_band):
        X = np.column_stack([P["xv"], xi] + P["num"] + ([band.astype(float)] if with_band else []) + P["cat"]); return X, dict(categorical_features=list(range(X.shape[1] - nc, X.shape[1])), **L.RK)
    X, kc = design(True); X0, kc0 = design(False); fit = lambda X, kc, k: HGBR(**kc).fit(X[k], R[k]); ic, ip = a[Dc[a]], a[Dp[a]]
    cap = lambda s: 100 * L.cap(s, R[b], .05); mc, mp = fit(X, kc, ic), fit(X, kc, ip); cc, cp = cap(mc.predict(X[b])), cap(mp.predict(X[b])); o.update(clr_a=cc, des_a=cp)
    o.update(clr_b=cap(fit(X0, kc0, ic).predict(X0[b])), des_b=cap(fit(X0, kc0, ip).predict(X0[b]))); n = min(len(ic), len(ip)); r2 = np.random.default_rng(90000 + rep)
    o.update(clr_c=cc if len(ic) == n else cap(fit(X, kc, np.sort(r2.choice(ic, n, replace=False))).predict(X[b])), des_c=cp if len(ip) == n else cap(fit(X, kc, np.sort(r2.choice(ip, n, replace=False))).predict(X[b])))
    for v in "abc": o["uplift_" + v] = 100 * (o["des_" + v] / o["clr_" + v] - 1)
    ca, te = b[:int(.6 * len(b))], b[int(.6 * len(b)):]; s = np.abs(R - mp.predict(X))
    for st, m in (("band", band), ("out", ~band)):
        k = ca[Dp[ca] & m[ca]]; t_ = te[m[te]]; o["ncal_" + st] = len(k); o["cov_wtd_" + st] = 100 * float(np.mean(s[t_] <= q_exact(s[k], 1 / ep[k], 1 / ep[t_])))
    q0 = L.wq(s[ca[Dc[ca]]], np.ones(int(Dc[ca].sum())), .9); o["cov_clr_band"] = 100 * float(np.mean(s[te[band[te]]] <= q0))
    return o


def main():
    for s in ("results", "logs"): os.makedirs(os.path.join(HERE, s), exist_ok=True)
    log = L.Log(os.path.join(HERE, "logs", "n15_log.txt")); ck = L.Checkpoint(os.path.join(HERE, "results", "n15_units.jsonl")); L.write_environment(HERE, os.path.join(HERE, "run_n15.py")); t0 = time.time(); log("%s  N15 start (API cost 0)" % L.stamp()); rows = []
    for which in ("A", "B"):
        P = N6.load(which)
        for kind in BANDS:
            for rate in N6.RATES:
                q = []
                for rep in range(N6.REPS):
                    key = "%s|%s|%.3f|%d" % (which, kind, rate, rep)
                    if not ck.has(key): ck.put(key, unit(P, kind, rate, rep))
                    q.append(ck.get(key))
                r = dict(file=which, band=kind, rate=rate, reps=len(q))
                for f in q[0]: r[f], r[f + "_hw"], _ = L.mean_ci([float(x[f]) for x in q])
                rows.append(r); log("%s %s %-7s rate %.3f | band share %.3f outcome share %.3f | uplift a %+.1f +/- %.1f, b (no band indicator) %+.1f +/- %.1f, c (equal labels) %+.1f +/- %.1f | weighted coverage band %.1f outside %.1f, clearance interval on the band %.1f"
                    % (L.stamp(), which, kind, rate, r["band_share"], r["band_outcome_share"], r["uplift_a"], r["uplift_a_hw"], r["uplift_b"], r["uplift_b_hw"], r["uplift_c"], r["uplift_c_hw"], r["cov_wtd_band"], r["cov_wtd_out"], r["cov_clr_band"]))
    with open(os.path.join(HERE, "results", "n15_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); [w.writerow({k: ("%.10g" % v if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}) for r in rows]
    log("%s  N15 end. wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
