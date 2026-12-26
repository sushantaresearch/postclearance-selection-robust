"""N12: three checks of the conformal layer (weights, widths, quantile). See Sections 5.4 and 6.4 of the paper.
Simulation only. API cost: 0.
Usage:  python -u run_n12.py <path to the folder revision>
Made by AI (Claude, model Opus 5.6) on 25 Dec 2026.
"""
import csv, os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
RUNS = os.path.abspath(sys.argv[1]); HERE = os.path.join(RUNS, "N12")
sys.path.insert(0, os.path.join(RUNS, "lib"))
import seps_r1_lib as L          # noqa: E402

NS_ = {}
src = open(os.path.join(RUNS, "code_archived_c7950af", "paper1_coverage.py"), encoding="utf-8").read()
exec(src.split("# PART A  Selection-valid conformal coverage table (coverage-by-stratum figure)")[0], NS_)
gen_c, wq = NS_["gen"], NS_["wq"]        # the archived generator with its band-shift argument, and its weighted quantile


def plain(s):
    return float(np.quantile(s, 0.9, method="higher")) if len(s) else float("nan")


def corrected(s):
    k = int(np.ceil(0.9 * (len(s) + 1)))
    return float(np.sort(s)[k - 1]) if len(s) and k <= len(s) else float("inf")


def split(N, seed):
    idx = np.arange(N); np.random.default_rng(seed).shuffle(idx)
    return idx[:int(.4 * N)], idx[int(.4 * N):int(.7 * N)], idx[int(.7 * N):]


def stress(d, seed, lab=None):
    X, R, D, cold = d["X"], d["R"], d["Dp"], d["cold"]; tr, ca, te = split(len(R), seed)
    m = HGBR(**L.RK).fit(X[tr][D[tr]], R[tr][D[tr]]); s = np.abs(R - m.predict(X)); b = cold if lab is None else lab
    sb, sn = s[ca][D[ca] & b[ca]], s[ca][D[ca] & ~b[ca]]; q, qf, qn = plain(sb), corrected(sb), plain(sn); C = cold[te]; bb = b[te][C]; st = s[te][C]
    return dict(ncal=len(sb), half=q, half_corr=None if np.isinf(qf) else qf, cover=100 * float(np.mean(st <= np.where(bb, q, qn))), cover_corr=100 * float(np.mean(st <= np.where(bb, qf, qn))))


def main():
    for s in ("results", "logs"):
        os.makedirs(os.path.join(HERE, s), exist_ok=True)
    log = L.Log(os.path.join(HERE, "logs", "n12_log.txt")); ck = L.Checkpoint(os.path.join(HERE, "results", "n12_units.jsonl"))
    L.write_environment(HERE, os.path.join(HERE, "run_n12.py")); t0 = time.time(); log("%s  N12 start (API cost 0)" % L.stamp()); rows = []
    log("A. calibration within strata, without and with the weights 1/e_p (nominal 90; N=40000)")
    for lab, ap in (("29.6", -1.2), ("5", -3.440), ("2", -4.412)):
        for i in range(8):
            key = "A|%s|%d" % (lab, i)
            if not ck.has(key):
                d = L.gen(9000 + i, 40000, True, True, a_p=ap); X, R, D, cold = d["X"], d["R"], d["Dp"], d["cold"]; e = L.sig(ap + .5 * X[:, 0] + .4 * X[:, 2] + 1.0 * cold)
                tr, ca, te = split(40000, 100 + i); Xt, Rt = X[tr][D[tr]], R[tr][D[tr]]
                m = HGBR(**L.RK).fit(Xt, Rt); s = np.abs(R - m.predict(X)); u = {}
                ql = HGBR(loss="quantile", quantile=.05, **L.RK).fit(Xt, Rt).predict(X); qh = HGBR(loss="quantile", quantile=.95, **L.RK).fit(Xt, Rt).predict(X); E = np.maximum(ql - R, R - qh)
                for st, mask in (("band", cold), ("out", ~cold)):
                    k = D[ca] & mask[ca]; tm = mask[te]; w = 1 / e[ca][k]; o = np.ones(int(k.sum()))
                    for nm, sc in (("abs", s), ("cqr", E)):
                        for wn, ww in (("unw", o), ("wtd", w)):
                            q = float(wq(sc[ca][k], ww, .9)); u["%s_%s_%s" % (nm, wn, st)] = 100 * float(np.mean(sc[te][tm] <= q)); u["%s_%s_%s_q" % (nm, wn, st)] = q
                    u["n_" + st] = int(k.sum()); u["mean_e_" + st] = float(e[mask].mean())
                ck.put(key, u)
        q = [ck.get("A|%s|%d" % (lab, i)) for i in range(8)]
        r = dict(part="A", setting=lab, **{f: float(np.mean([x[f] for x in q[:6]] if f.startswith("cqr") else [x[f] for x in q])) for f in q[0]}); rows.append(r)
        log("  rate %4s%%: absolute residual, band %.1f -> %.1f, outside %.1f -> %.1f, half-width band %.2f -> %.2f, outside %.2f -> %.2f | adaptive (6 seeds), band %.1f -> %.1f, outside %.1f -> %.1f | band calibration cases %.0f"
            % (lab, r["abs_unw_band"], r["abs_wtd_band"], r["abs_unw_out"], r["abs_wtd_out"], r["abs_unw_band_q"], r["abs_wtd_band_q"], r["abs_unw_out_q"], r["abs_wtd_out_q"], r["cqr_unw_band"], r["cqr_wtd_band"], r["cqr_unw_out"], r["cqr_wtd_out"], r["n_band"]))
    log("B and C. stress tests: half-width of the band interval; plain and corrected quantile")
    def job(part, setting, make, n):
        for i in range(n):
            key = "%s|%s|%d" % (part, setting, i)
            if not ck.has(key):
                ck.put(key, make(i))
        q = [ck.get("%s|%s|%d" % (part, setting, i)) for i in range(n)]; fin = [x["half_corr"] for x in q if x["half_corr"] is not None]
        r = dict(part=part, setting=setting, ncal=float(np.mean([x["ncal"] for x in q])), half=float(np.mean([x["half"] for x in q])), cover=float(np.mean([x["cover"] for x in q])),
                 cover_corr=float(np.mean([x["cover_corr"] for x in q])), corr_finite=len(fin), seeds=n); rows.append(r)
        log("  %-9s %6s  calibration cases %5.0f  half-width %6.2f  coverage %.1f | corrected quantile: finite in %d of %d seeds, coverage %.1f" % (part, setting, r["ncal"], r["half"], r["cover"], len(fin), n, r["cover_corr"]))
    for c in (1.0, 0.0, -1.0, -2.0, -3.0, -4.0):
        job("overlap", "%.0f" % c, lambda i, c=c: stress(gen_c(7000 + i, 20000, cold_pca=c), 50 + i), 6)
    for N in (2000, 5000, 10000, 20000, 40000):
        job("size", str(N), lambda i, N=N: stress(gen_c(7000 + i, N), 50 + i), 8)
    for rho in (0.0, 0.05, 0.10, 0.20, 0.40):
        def mk(i, rho=rho):
            d = gen_c(7000 + i, 40000); flip = np.random.default_rng(50 + i).random(40000) < rho
            return stress(d, 70 + i, np.where(flip, ~d["cold"], d["cold"]))
        job("mislabel", "%.2f" % rho, mk, 6)
    keys = []; [keys.append(k) for r in rows for k in r if k not in keys]
    with open(os.path.join(HERE, "results", "n12_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow({k: ("%.10g" % v if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}) for r in rows]
    log("%s  N12 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
