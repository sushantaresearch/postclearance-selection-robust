"""N16: the weighted conformal intervals of N12 and N6 with the weight of the new declaration, and a fixed-file standard error for N6.
See Section 5.4 and Tables S11 and S13 of the paper.  API cost: 0.
Usage:  python -u run_n16.py <path to the folder revision> <folder with the two csv files of N6>
Finished units are kept in results/n16_units.jsonl; a re-run skips them.
Made by AI (Claude, model Opus 5.6) on 26 Dec 2026.
"""
import csv, importlib.util, json, os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC, HistGradientBoostingRegressor as HGBR
from sklearn.model_selection import KFold

RUNS = os.path.abspath(sys.argv[1]); HERE = os.path.join(RUNS, "N16"); sys.path.insert(0, os.path.join(RUNS, "lib"))
import seps_r1_lib as L                      # noqa: E402
from test_point_quantile import q_exact      # noqa: E402
_s = importlib.util.spec_from_file_location("run_n6", os.path.join(RUNS, "N6", "run_n6.py")); N6 = importlib.util.module_from_spec(_s); _s.loader.exec_module(N6)
RATES = (("29.6", -1.2), ("5", -3.440), ("2", -4.412))
load = lambda f: {j["key"]: j["value"] for j in map(json.loads, open(os.path.join(RUNS, f)))}


def pair(o, name, s_ca, w_ca, s_te, w_te, old):
    """Coverage and half-width without and with the weight of the new declaration; the first must equal the stored value."""
    q0 = float(L.wq(s_ca, w_ca, .9)); c0 = 100 * float(np.mean(s_te <= q0)); assert old is None or abs(c0 - old) < 1e-9, (name, c0, old)
    q = q_exact(s_ca, w_ca, w_te); o.update({name + "_old": c0, name + "_old_q": q0, name: 100 * float(np.mean(s_te <= q)), name + "_q": float(np.median(q)) if np.isfinite(np.median(q)) else None, name + "_inf": 100 * float(np.mean(~np.isfinite(q)))})


def part_a(ap, i, ref):
    d = L.gen(9000 + i, 40000, True, True, a_p=ap); X, R, D, cold = d["X"], d["R"], d["Dp"], d["cold"]; e = L.sig(ap + .5 * X[:, 0] + .4 * X[:, 2] + 1.0 * cold); w = 1 / e
    tr, ca, te = L._split(40000, i, .4, .7); Xt, Rt = X[tr][D[tr]], R[tr][D[tr]]; s = np.abs(R - HGBR(**L.RK).fit(Xt, Rt).predict(X)); o = {}
    ql = HGBR(loss="quantile", quantile=.05, **L.RK).fit(Xt, Rt).predict(X); qh = HGBR(loss="quantile", quantile=.95, **L.RK).fit(Xt, Rt).predict(X); E = np.maximum(ql - R, R - qh)
    for st, m in (("band", cold), ("out", ~cold)):
        k = ca[D[ca] & m[ca]]; t = te[m[te]]
        for nm, sc in (("abs", s), ("cqr", E)): pair(o, "%s_%s" % (nm, st), sc[k], w[k], sc[t], w[t], ref["%s_wtd_%s" % (nm, st)])
    k = ca[D[ca]]; q0 = L.wq(s[k], w[k], .9); q = q_exact(s[k], w[k], w[te])                     # one interval for all declarations
    for st, m in (("band", cold[te]), ("out", ~cold[te]), ("all", np.ones(len(te), bool))): o["one_%s_old" % st] = 100 * float(np.mean((s[te] <= q0)[m])); o["one_" + st] = 100 * float(np.mean((s[te] <= q)[m]))
    return o


def part_b(P, band, rate, rep, ref):
    R, xv, xi = P["R"], np.nan_to_num(P["xv"]), P["xi"]; N = len(R); g = np.random.default_rng(80000 + rep); g.normal(0, 1, N); g.integers(0, 4, N); g.random(N); up = g.random(N)       # the draws of N6
    linp = 0.5 * xv + 0.4 * xi + 1.0 * band; ep = L.sig(N6.solve(linp, np.ones(N), rate) + linp); Dp = up < ep; assert int(Dp.sum()) == ref["n_dp"]
    X = np.column_stack([P["xv"], xi] + P["num"] + [band.astype(float)] + P["cat"]); nc = len(P["cat"]); kc = dict(categorical_features=list(range(X.shape[1] - nc, X.shape[1])), **L.RK); o = {}
    tr, ca, te = L._split(N, rep, .4, .7); s = np.abs(R - HGBR(**kc).fit(X[tr][Dp[tr]], R[tr][Dp[tr]]).predict(X))
    for st, m in (("band", band), ("out", ~band)): k = ca[Dp[ca] & m[ca]]; t = te[m[te]]; pair(o, "abs_" + st, s[k], 1 / ep[k], s[t], 1 / ep[t], ref["cov_wtd_" + st])
    m, e = np.zeros(N), np.zeros(N)
    for a, b in KFold(5, shuffle=True, random_state=rep).split(X): k = Dp[a]; m[b] = HGBR(**kc).fit(X[a][k], R[a][k]).predict(X[b]); e[b] = HGBC(**kc).fit(X[a], Dp[a].astype(int)).predict_proba(X[b])[:, 1]
    T = R.mean(); e = np.clip(e, L.EPS, 1 - L.EPS)
    for tag, p in (("design", e), ("known", ep)):
        phi = m + Dp * (R - m) / p; est = phi.mean(); assert abs(100 * (est - T) / T - ref[tag]) < 1e-9; se = np.sqrt(np.sum(Dp * (1 - p) / p ** 2 * (R - m) ** 2)) / N; se0 = phi.std(ddof=1) / np.sqrt(N)
        o.update({tag + "_fixed_cover": bool(abs(est - T) <= 1.96 * se), tag + "_cover": bool(abs(est - T) <= 1.96 * se0), tag + "_se_ratio": float(se / se0)})
    return o


def main():
    for s in ("results", "logs"): os.makedirs(os.path.join(HERE, s), exist_ok=True)
    log = L.Log(os.path.join(HERE, "logs", "n16_log.txt")); ck = L.Checkpoint(os.path.join(HERE, "results", "n16_units.jsonl")); L.write_environment(HERE, os.path.join(HERE, "run_n16.py")); t0 = time.time(); log("%s  N16 start (API cost 0)" % L.stamp()); rows = []
    r12, r6 = load("N12/results/n12_units.jsonl"), load("N6/results/n6_units.jsonl")
    def fold(setting, part, q):
        r = dict(part=part, setting=setting)
        for f in q[0]:
            v = [x[f] for x in (q[:6] if f.startswith("cqr") and part == "A" else q) if x[f] is not None]; r[f] = int(sum(v)) if f.endswith("cover") else float(np.mean(v)) if v else None
        rows.append(r); return r
    for lab, ap in RATES:
        q = []
        for i in range(8):
            key = "A|%s|%d" % (lab, i)
            if not ck.has(key): ck.put(key, part_a(ap, i, r12[key]))
            q.append(ck.get(key))
        r = fold(lab, "A", q); log("A rate %4s | absolute residual: band %.2f -> %.2f, outside %.2f -> %.2f, half-width band %.2f -> %.2f, outside %.2f -> %.2f, infinite band %.2f%% | adaptive: band %.2f -> %.2f, outside %.2f -> %.2f | one interval: band %.2f -> %.2f, all %.2f -> %.2f"
            % (lab, r["abs_band_old"], r["abs_band"], r["abs_out_old"], r["abs_out"], r["abs_band_old_q"], r["abs_band_q"], r["abs_out_old_q"], r["abs_out_q"], r["abs_band_inf"], r["cqr_band_old"], r["cqr_band"], r["cqr_out_old"], r["cqr_out"], r["one_band_old"], r["one_band"], r["one_all_old"], r["one_all"]))
    for which in ("A", "B"):
        P = N6.load(which)
        for bn, band in N6.bands(P["hs6"], P["R"]).items():
            for rate in N6.RATES:
                q = []
                for rep in range(N6.REPS):
                    k6 = "%s|%s|%.3f|%d" % (which, bn, rate, rep); key = "B|" + k6
                    if not ck.has(key): ck.put(key, part_b(P, band, rate, rep, r6[k6]))
                    q.append(ck.get(key))
                r = fold("%s|%s|%.3f" % (which, bn, rate), "B", q); log("%s B %s %-7s rate %.3f | band %.2f -> %.2f, outside %.2f -> %.2f | fixed-file standard error: %.2f and %.2f of the other; covers %d and %d of %d (before %d and %d)"
                    % (L.stamp(), which, bn, rate, r["abs_band_old"], r["abs_band"], r["abs_out_old"], r["abs_out"], r["design_se_ratio"], r["known_se_ratio"], r["design_fixed_cover"], r["known_fixed_cover"], len(q), r["design_cover"], r["known_cover"]))
    keys = []; [keys.append(k) for r in rows for k in r if k not in keys]
    with open(os.path.join(HERE, "results", "n16_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); [w.writerow({k: ("%.10g" % v if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}) for r in rows]
    log("%s  N16 end. wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
