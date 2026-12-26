"""N6: semi-synthetic test on two public customs files. Sources, checksums and the note on the third band: DATA_SOURCES.md.
The files are not distributed with this code; give the folder that holds them.
API cost: 0.
Usage:  python -u run_n6.py <path to the folder revision> <folder with the two csv files>
Finished units are kept in results/n6_units.jsonl; a re-run skips them.
Made by AI (Claude, model Opus 5.6) on 25 Dec 2026.
"""
import csv, hashlib, os, sys, time
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC, HistGradientBoostingRegressor as HGBR
from sklearn.model_selection import KFold

RUNS, DATA = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); HERE = os.path.join(RUNS, "N6")
sys.path.insert(0, os.path.join(RUNS, "lib"))
import seps_r1_lib as L          # noqa: E402
SMOKE = bool(os.environ.get("SEPS_SMOKE")); REPS = 12; RATES = (0.296, 0.05)
FILES = {"A": ("synthetic-imports-declarations.csv", "e89c97727f2193f328759cfbc9c4a9ad1a93886c1bd6d3af8e5eded2afee67c6"),
         "B": ("df_syn_eng.csv", "cb6984e165994f7c92958113b9a3c86a5f5f6891ad23192fc23f39301b537767")}


def nscore(v):
    out = np.full(len(v), np.nan); k = np.isfinite(v); out[k] = norm.ppf((rankdata(v[k]) - 0.5) / k.sum()); return out


def codes(col):
    return np.unique(np.asarray(col, dtype=str), return_inverse=True)[1].astype(float)


def load(which):
    name, want = FILES[which]; raw = open(os.path.join(DATA, name), "rb").read()
    assert hashlib.sha256(raw).hexdigest() == want, "file differs from the one in the design note"
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines())); c = lambda n: [r[n] for r in rows]; f = lambda n: np.array(c(n), float)
    if which == "A":
        hs = np.array([s.zfill(10) for s in c("tariff.code")]); val, wt, imp, R = f("cif.value"), f("gross.weight"), c("importer.id"), f("revenue")
        num = [np.log(val), np.log(wt), np.log(f("quantity")), f("total.taxes") / val, np.array([int(s[3:5]) for s in c("sgd.date")], float)]
        cat = [codes(c("office.id")), codes(c("country"))]
    else:
        hs = np.array([s.zfill(6) for s in c("HS6 Code")]); val, wt, imp, R = f("Item Price"), f("Net Mass"), c("Importer ID"), f("Fraud")
        lg = lambda v: np.log(np.where(v > 0, v, np.nan)); num = [lg(val), lg(wt), f("Tax Rate"), np.array([int(s[5:7]) for s in c("Date")], float)]
        cat = [codes(c(n)) for n in ("Office ID", "Country of Departure", "Country of Origin", "Process Type", "Import Type", "Import Use", "Payment Type", "Mode of Transport", "Tax Type", "Country of Origin Indicator")]
    hs6 = np.array([s[:6] for s in hs]); hs4 = codes([s[:4] for s in hs]).astype(int); hs2 = codes([s[:2] for s in hs])
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.log(np.where((val > 0) & (wt > 0), val / np.where(wt > 0, wt, 1), np.nan))
    med = np.array([np.nanmedian(uv[hs4 == g]) if np.isfinite(uv[hs4 == g]).any() else np.nan for g in range(hs4.max() + 1)])
    xv = nscore(-(uv - med[hs4])); _, inv, cnt = np.unique(imp, return_inverse=True, return_counts=True); xi = nscore(-np.log(cnt[inv].astype(float)))
    return dict(R=R, hs6=hs6, xv=xv, xi=xi, num=num + [hs6.astype(float)], cat=cat + [hs2])


def bands(hs6, R, limit=0.23):
    u, inv, n = np.unique(hs6, return_inverse=True, return_counts=True); mean = np.bincount(inv, R) / n; N = len(R)
    def greedy(order):
        s, take = 0, []
        for j in order:
            if (s + n[j]) / N <= limit:
                take.append(j); s += n[j]
        return np.isin(inv, take)
    neutral = greedy(sorted(range(len(u)), key=lambda j: hashlib.sha256(("N6-band|" + str(u[j])).encode()).hexdigest()))
    rich = greedy([j for j in np.argsort(-mean, kind="stable") if n[j] >= 50])
    # third band, added during the run (DATA_SOURCES.md): the same rule by chapter, because the line rule does not give a rich band in file A
    u, inv, n = np.unique([h[:2] for h in hs6], return_inverse=True, return_counts=True); mean = np.bincount(inv, R) / n
    chapter = greedy([j for j in np.argsort(-mean, kind="stable") if n[j] >= 50])
    return dict(neutral=neutral, rich=rich, chapter=chapter)


def solve(lin, mult, target):
    lo, hi = -15.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.mean(mult * L.sig(mid + lin)) < target else (lo, mid)
    return (lo + hi) / 2


def unit(P, band, rate, rep, clearance):
    R, xv, xi = P["R"], np.nan_to_num(P["xv"]), P["xi"]; N = len(R); g = np.random.default_rng(80000 + rep)
    U = 0.9 * (R > 0) + g.normal(0, 1, N); z = g.integers(0, 4, N) - 1.5; uc, up = g.random(N), g.random(N)
    lin = 0.9 * xv + 0.5 * xi + 1.0 * U - 1.2 * z; ec = (~band) * L.sig(solve(lin, ~band, 0.125) + lin); Dc = uc < ec
    linp = 0.5 * xv + 0.4 * xi + 1.0 * band; ep = L.sig(solve(linp, np.ones(N), rate) + linp); Dp = up < ep
    X = np.column_stack([P["xv"], xi] + P["num"] + [band.astype(float)] + P["cat"]); nc = len(P["cat"]); kc = dict(categorical_features=list(range(X.shape[1] - nc, X.shape[1])), **L.RK)
    folds = list(KFold(5, shuffle=True, random_state=rep).split(X)); T = R.mean(); pc = lambda v: float(100 * (v - T) / T)
    def clf(D):
        p = np.zeros(N)
        for tr, te in folds:
            p[te] = HGBC(**kc).fit(X[tr], D[tr].astype(int)).predict_proba(X[te])[:, 1]
        return np.clip(p, L.EPS, 1 - L.EPS)
    def reg(D):
        p = np.zeros(N)
        for tr, te in folds:
            k = D[tr]; p[te] = HGBR(**kc).fit(X[tr][k], R[tr][k]).predict(X[te])
        return p
    o = dict(truth=float(T), n_dc=int(Dc.sum()), n_dp=int(Dp.sum()), dc_in_band=int((Dc & band).sum()), band_share=float(band.mean()), band_outcome_share=float(R[band].sum() / R.sum()), rate_band=float(Dp[band].mean()), rate_out=float(Dp[~band].mean()))
    if clearance:
        e, m = clf(Dc), reg(Dc); y = R[Dc]; o.update(naive=pc(y.mean()), ipw_clr=pc(np.sum(y / e[Dc]) / np.sum(1 / e[Dc])), aipw_clr=pc(np.mean(m + Dc * (R - m) / e)))
    e, m = clf(Dp), reg(Dp)
    for tag, p in (("design", e), ("known", ep)):
        phi = m + Dp * (R - m) / p; se = phi.std(ddof=1) / np.sqrt(N); o.update({tag: pc(phi.mean()), tag + "_sepct": float(100 * se / T), tag + "_cover": bool(abs(phi.mean() - T) <= 1.96 * se)})
    idx = np.arange(N); np.random.default_rng(10 + rep).shuffle(idx); a, b = idx[:N // 2], idx[N // 2:]
    sc = {t: HGBR(**kc).fit(X[a][D[a]], R[a][D[a]]).predict(X[b]) for t, D in (("clr", Dc), ("des", Dp))}
    for k, kt in ((.05, "05"), (.10, "10")):
        cc, cd = 100 * L.cap(sc["clr"], R[b], k), 100 * L.cap(sc["des"], R[b], k); o.update({"cap_clr_" + kt: cc, "cap_des_" + kt: cd, "uplift_" + kt: 100 * (cd / cc - 1) if cc > 0 else None})
    tr, ca, te = L._split(N, rep, .4, .7); mh = HGBR(**kc).fit(X[tr][Dp[tr]], R[tr][Dp[tr]]); s = np.abs(R - mh.predict(X))
    q0 = L.wq(s[ca][Dc[ca]], np.ones(int(Dc[ca].sum())), .9)
    for st, msk in (("band", band), ("out", ~band)):
        k = Dp[ca] & msk[ca]; t_ = msk[te]; o["ncal_" + st] = int(k.sum())
        for wn, w in (("unw", np.ones(int(k.sum()))), ("wtd", 1 / ep[ca][k])):
            o["cov_%s_%s" % (wn, st)] = 100 * float(np.mean(s[te][t_] <= L.wq(s[ca][k], w, .9)))
        o["cov_clr_" + st] = 100 * float(np.mean(s[te][t_] <= q0))
    return o


def main():
    out = HERE if not SMOKE else os.environ["SEPS_SMOKE"]
    for s in ("results", "logs"):
        os.makedirs(os.path.join(out, s), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n6_log.txt")); ck = L.Checkpoint(os.path.join(out, "results", "n6_units.jsonl"))
    L.write_environment(out, os.path.join(HERE, "run_n6.py")); t0 = time.time(); log("%s  N6 start (API cost 0)%s" % (L.stamp(), "  SMOKE TEST: outcome shuffled, small sample. NOT results." if SMOKE else "")); rows = []
    for which in ("A", "B"):
        P = load(which)
        if SMOKE:
            k = np.random.default_rng(1).permutation(len(P["R"]))[:9000]; P = dict(R=np.random.default_rng(2).permutation(P["R"][k]), hs6=P["hs6"][k], xv=P["xv"][k], xi=P["xi"][k], num=[v[k] for v in P["num"]], cat=[v[k] for v in P["cat"]])
        for bn, band in bands(P["hs6"], P["R"]).items():
            for rate in RATES:
                reps = range(2 if SMOKE else REPS)
                for rep in reps:
                    key = "%s|%s|%.3f|%d" % (which, bn, rate, rep)
                    if not ck.has(key):
                        ck.put(key, unit(P, band, rate, rep, rate == RATES[0]))
                q = [ck.get("%s|%s|%.3f|%d" % (which, bn, rate, r)) for r in reps]; r = dict(file=which, band=bn, rate=rate, reps=len(q), N=len(P["R"]), mean_outcome=q[0]["truth"], outcome_prevalence=float((P["R"] > 0).mean()))
                for f in q[0]:
                    if f in ("truth",):
                        continue
                    v = [x[f] for x in q if x.get(f) is not None]
                    if f.endswith("_cover"):
                        r[f] = int(sum(v)); continue
                    mm, hw, _ = L.mean_ci([float(x) for x in v]); r[f] = mm; r[f + "_hw"] = hw
                    if f in ("design", "known"):
                        r[f + "_rmse"] = float(np.sqrt(np.mean(np.square(v))))
                rows.append(r)
                log("%s %s %-7s rate %.3f | band share %.3f outcome share %.3f | naive %s ipw %s aipw %s | design %+.1f +/- %.1f rmse %.1f cover %d | known e %+.1f +/- %.1f rmse %.1f cover %d | capture5 %.1f vs %.1f uplift %+.1f +/- %.1f | band cover unw %.1f wtd %.1f clr %.1f outside unw %.1f wtd %.1f ncal %.0f | Dc in band %.0f, n_dc %.0f n_dp %.0f"
                    % (L.stamp(), which, bn, rate, r["band_share"], r["band_outcome_share"], *["%+.1f" % r[k] if k in r else "-" for k in ("naive", "ipw_clr", "aipw_clr")], r["design"], r["design_hw"], r["design_rmse"], r["design_cover"], r["known"], r["known_hw"], r["known_rmse"], r["known_cover"],
                       r["cap_clr_05"], r["cap_des_05"], r["uplift_05"], r["uplift_05_hw"], r["cov_unw_band"], r["cov_wtd_band"], r["cov_clr_band"], r["cov_unw_out"], r["cov_wtd_out"], r["ncal_band"], r["dc_in_band"], r["n_dc"], r["n_dp"]))
    keys = []; [keys.append(k) for r in rows for k in r if k not in keys]
    with open(os.path.join(out, "results", "n6_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow({k: ("%.10g" % v if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}) for r in rows]
    log("%s  N6 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
