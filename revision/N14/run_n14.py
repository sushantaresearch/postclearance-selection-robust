"""N14: checks on the conformal weights, the inspected-only evaluation, the allocation rule, the sensitivity interval and the seed intervals.
See Sections 4.2, 4.5, 5.3, 5.5 and 6.2 and Section S4 of the paper.
Simulation and closed-form integrals only. API cost: 0.
Usage:  python -u run_n14.py <path to the folder revision> [parts, default ABCDEFGH]
Finished units are kept in results/n14_units.jsonl; a re-run skips them.
Made by AI (Claude, model Opus 5.6) on 26 Dec 2026.
"""
import csv, json, os, sys, time
import numpy as np
from scipy.stats import binom, norm, t as student
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR

RUNS = os.path.abspath(sys.argv[1]); HERE = os.path.join(RUNS, "N14"); PARTS = sys.argv[2] if len(sys.argv) > 2 else "ABCDEFGH"
sys.path.insert(0, os.path.join(RUNS, "lib")); sys.path.insert(0, os.path.join(RUNS, "N8"))
import seps_r1_lib as L          # noqa: E402

import importlib.util            # noqa: E402
_s = importlib.util.spec_from_file_location("run_n8", os.path.join(RUNS, "N8", "run_n8.py")); N8 = importlib.util.module_from_spec(_s); _s.loader.exec_module(N8)

RATES = (("29.6", -1.2), ("5", -3.440), ("2", -4.412)); sig = L.sig


# ---------------------------------------------------------------- A
def q_with_test_point(scores, w, wx, level=0.9):
    """Weighted split-conformal quantile with the weight wx of each test point placed at infinity."""
    o = np.argsort(scores); s, c = scores[o], np.cumsum(w[o]); k = np.searchsorted(c, level * (c[-1] + wx) - 1e-12, side="left")
    return np.where(k < len(s), np.append(s, np.inf)[np.minimum(k, len(s))], np.inf)


def part_a(ap, i):
    d = L.gen(9000 + i, 40000, True, True, a_p=ap); X, R, D, cold = d["X"], d["R"], d["Dp"], d["cold"]; e = sig(ap + .5 * X[:, 0] + .4 * X[:, 2] + 1.0 * cold)
    tr, ca, te = L._split(40000, i, .4, .7); m = HGBR(**L.RK).fit(X[tr][D[tr]], R[tr][D[tr]]); s = np.abs(R - m.predict(X)); u = {}
    for st, mask in (("band", cold), ("out", ~cold)):
        k = D[ca] & mask[ca]; tm = mask[te]; q0 = float(L.wq(s[ca][k], 1 / e[ca][k], .9)); q = q_with_test_point(s[ca][k], 1 / e[ca][k], 1 / e[te][tm])
        f = np.isfinite(q); u["plain_" + st] = 100 * float(np.mean(s[te][tm] <= q0)); u["exact_" + st] = 100 * float(np.mean(s[te][tm] <= q)); u["infinite_" + st] = 100 * float(np.mean(~f))
        u["half_plain_" + st] = q0; u["half_exact_" + st] = float(np.median(q)) if f.mean() > .5 else None
    return u


# ---------------------------------------------------------------- B
def part_b(i):
    d = L.gen(5000 + i, 60000, True, True); X, R, Dc, Dp = d["X"], d["R"], d["Dc"], d["Dp"]; idx = np.arange(60000); np.random.default_rng(20 + i).shuffle(idx); tr, te = idx[:30000], idx[30000:]; u = {}
    for tag, D in (("clr", Dc), ("des", Dp)):
        s = HGBR(**L.RK).fit(X[tr][D[tr]], R[tr][D[tr]]).predict(X[te]); r, ins = R[te], Dc[te]; pick = np.zeros(len(te), bool); pick[np.argsort(-s)[:1500]] = True
        u[tag + "_field"] = 100 * L.cap(s, r, .05); u[tag + "_reranked"] = 100 * L.cap(s[ins], r[ins], .05); u[tag + "_fixed"] = 100 * float(r[ins & pick].sum() / r[ins].sum())
    return u


# ---------------------------------------------------------------- C, D, E: quadrature on the generator of Section S2
XG, WG = np.polynomial.hermite_e.hermegauss(120); WG = WG / WG.sum(); UG, WU = np.polynomial.hermite_e.hermegauss(60); WU = WU / WU.sum(); CAP = L.RCAP
PB = float(norm.cdf(1.2) - norm.cdf(0.4)); A_, B_ = np.meshgrid(XG, XG, indexing="ij"); W2 = np.outer(WG, WG)


def capped(mu, s=0.9):
    """E[Y], E[Y^2] and a function q -> (P(Y <= q), E[(Y - q)+]) for Y = min(exp(N(mu, s^2)), CAP)."""
    z = (np.log(CAP) - mu) / s; e1 = np.exp(mu + s * s / 2) * norm.cdf(z - s) + CAP * norm.sf(z); e2 = np.exp(2 * mu + 2 * s * s) * norm.cdf(z - 2 * s) + CAP ** 2 * norm.sf(z)
    def at(q):
        zq = (np.log(np.maximum(q, 1e-300)) - mu) / s; part = np.exp(mu + s * s / 2) * (norm.cdf(z - s) - norm.cdf(zq - s)) + CAP * norm.sf(z) - q * norm.sf(zq)
        return np.where(q >= CAP, 1.0, norm.cdf(zq)), np.where(q >= CAP, 0.0, part)
    return e1, e2, at


def cell(cold, lam=0.0, ap=-1.2):
    ip = -5.6 + 1.4 * A_ + 1.0 * B_ + 1.8 * cold; ie = ap + .5 * A_ + .4 * B_ + 1.0 * cold; pu = sig(ip[..., None] + .9 * UG); eu = sig(ie[..., None] + lam * UG)
    p = pu @ WU; e0 = eu @ WU; e1 = ((pu * eu) @ WU) / p; mu = .9 * A_ + 1.0 * cold; y1, y2, at = capped(mu)
    return dict(p=p, e0=e0, e_pos=e1, m=p * y1, v=p * y2 - (p * y1) ** 2, y1=y1, at=at)


def part_c(log):
    c = cell(1.0); E = lambda f: float((W2 * f).sum()); tb = E(c["m"]); tau2 = E(c["m"] ** 2) - tb ** 2; om2 = E(c["v"]); nB = 60000 * PB; bstar = om2 / (nB * .15 ** 2 - tau2)
    out = dict(theta_band=tb, tau2=tau2, omega2=om2, n_B=nB, b_star=bstar)
    for lab, ap in RATES:
        e = sig(ap + .5 * A_ + .4 * B_ + 1.0); mean = E(e); out["band_rate_" + lab] = mean; out["se_flat_" + lab] = float(np.sqrt((tau2 + om2 / mean) / nB)); out["se_design_" + lab] = float(np.sqrt((tau2 + E(c["v"] / e)) / nB))
    return out


def part_d(log):
    cs = [(PB, cell(1.0)), (1 - PB, cell(0.0))]; E = lambda k: float(sum(w * (W2 * f).sum() for (w, _), f in zip(cs, k))); th = E([c["m"] for _, c in cs]); out = dict(theta=th)
    for G in (1.25, 1.5, 1.65, 2.0, 3.0):
        ends = {}
        for side, t in (("hi", G / (1 + G)), ("lo", 1 / (1 + G))):
            mu_, pos = [], []
            for _, c in cs:
                p, at = c["p"], c["at"]; need = p > 1 - t; lo, hi = np.zeros_like(p), np.full_like(p, CAP)
                for _k in range(80):
                    mid = (lo + hi) / 2; F = 1 - p + p * at(mid)[0]; lo, hi = np.where(F < t, mid, lo), np.where(F < t, hi, mid)
                q = np.where(need, hi, 0.0); plus = p * np.where(q > 0, at(q)[1], c["y1"]); minus = q - c["m"] + plus          # E(q - R)+ = q - E R + E(R - q)+
                mu_.append(q + G * plus - minus / G if side == "hi" else q + plus / G - G * minus); pos.append(need)
            e = [c["e0"] for _, c in cs]; m = [c["m"] for _, c in cs]; f = G if side == "hi" else 1 / G
            ends[side] = 100 * (E([a * b + (1 - a) * z for a, b, z in zip(e, m, mu_)]) / th - 1); ends["simple_" + side] = 100 * (E([a * b + (1 - a) * f * b for a, b in zip(e, m)]) / th - 1)
            ends["share_" + side] = 100 * E([x.astype(float) for x in pos]); ends["duty_" + side] = 100 * E([x * b for x, b in zip(pos, m)]) / th
        out["%.2f" % G] = ends
    return out


def part_e(log):
    out = {}
    for lam in (0.3, 0.6, 0.9, 1.2, 1.6, 2.0):
        cs = [(PB, cell(1.0, lam)), (1 - PB, cell(0.0, lam))]; num = den = 0.0; top = 0.0
        for w, c in cs:
            o = (c["e_pos"] / (1 - c["e_pos"])) / (c["e0"] / (1 - c["e0"])); f = w * W2 * c["p"]; num += float((f * (o > 3)).sum()); den += float(f.sum()); top += float((f * o).sum())
        out["%.1f" % lam] = dict(share_above_3=100 * num / den, mean_odds_ratio=top / den)
    return out


# ---------------------------------------------------------------- F
def part_f(key, ref):
    kind, tag, i = key.split("|"); i = int(i)
    if kind == "D":
        d = N8.gen_leak(7000 + i, N8.N, float(tag)); D = d["Dp"]
    else:
        cf, cold_on = {t: (a, b) for t, a, b in N8.REGIMES}[tag]; d = L.gen(3000 + i, N8.N, cf, cold_on); D = d["Dc"]
    X, R = d["X"], d["R"]; truth = float(R.mean()); assert abs(truth - ref["truth"]) < 1e-12
    e = L.cf_clf(X, D, i); side = "lower" if truth <= ref["point"] else "upper"; g = ref["gstar_sharp"]; grid = [G for G in N8.GRID if G > 1.0 and (g is None or G < g)]; hit = None
    for G in grid:
        v = N8.sharp_side(X, R, D, e, i, G, side)[0]
        if (v <= truth) if side == "lower" else (v >= truth):
            hit = G; break
    return dict(reported=g, first=hit if hit is not None else g, evaluated=len(grid) if hit is None else grid.index(hit) + 1, both_contain=None if g in (None, 1.0) else bool(ref["gstar_sharp_interval"][0] <= truth <= ref["gstar_sharp_interval"][1]))


def main():
    for s in ("results", "logs"): os.makedirs(os.path.join(HERE, s), exist_ok=True)
    tag = "" if PARTS == "ABCDEFGH" else "_" + PARTS; log = L.Log(os.path.join(HERE, "logs", "n14_log%s.txt" % tag)); ck = L.Checkpoint(os.path.join(HERE, "results", "n14_units%s.jsonl" % tag))
    L.write_environment(HERE, os.path.join(HERE, "run_n14.py")); t0 = time.time(); log("%s  N14 start, parts %s (API cost 0)" % (L.stamp(), PARTS)); rows = []; put = lambda part, setting, quantity, value: rows.append(dict(part=part, setting=setting, quantity=quantity, value=value if isinstance(value, (str, int)) else "%.10g" % value))
    def got(k, f):
        if not ck.has(k): ck.put(k, f())
        return ck.get(k)
    if "A" in PARTS:
        for lab, ap in RATES:
            q = [got("A|%s|%d" % (lab, i), lambda i=i: part_a(ap, i)) for i in range(8)]
            for f in q[0]:
                v = [x[f] for x in q if x[f] is not None]; put("A", lab, f, float(np.mean(v)) if len(v) == 8 else float("nan"))
            log("A rate %s: %s" % (lab, {f: round(float(np.mean([x[f] for x in q if x[f] is not None] or [np.nan])), 2) for f in q[0]}))
    if "B" in PARTS:
        q = [got("B|%d" % i, lambda i=i: part_b(i)) for i in range(50)]
        for f in q[0]: put("B", "50 seeds", f, float(np.mean([x[f] for x in q])))
        for a in ("clr", "des"):
            for b in ("reranked", "fixed"): m, h, _ = L.mean_ci([x[a + "_" + b] - x[a + "_field"] for x in q]); put("B", "50 seeds", "%s_%s_minus_field" % (a, b), m); put("B", "50 seeds", "%s_%s_minus_field_hw" % (a, b), h); log("B %s %s minus field %+.1f +/- %.1f" % (a, b, m, h))
    for p, f in (("C", part_c), ("D", part_d), ("E", part_e)):
        if p in PARTS:
            o = f(log); log("%s %s" % (p, json.dumps(o, default=lambda v: float(v))))
            for k, v in o.items():
                if isinstance(v, dict): [put(p, k, a, float(b)) for a, b in v.items()]
                else: put(p, "", k, float(v))
    if "F" in PARTS:
        ref = {j["key"]: j["value"] for j in map(json.loads, open(os.path.join(RUNS, "N8", "results", "n8_units.jsonl")))}; res = {k: got("F|" + k, lambda k=k: part_f(k, ref[k])) for k in ref}
        early = {k: v for k, v in res.items() if v["first"] != v["reported"]}; put("F", "120 cases of N8", "cases", len(res)); put("F", "120 cases of N8", "earlier_crossing", len(early)); put("F", "120 cases of N8", "other_end_misses", sum(v["both_contain"] is False for v in res.values()))
        put("F", "120 cases of N8", "largest_difference", max([v["reported"] - v["first"] for v in early.values() if v["reported"]] or [0.0])); log("F cases %d, earlier crossing %d %s, other end misses %d" % (len(res), len(early), json.dumps(early), rows[-2]["value"]))
        for grp in sorted({k.rsplit("|", 1)[0] for k in res}):
            a, b = ([v[f] for k, v in res.items() if k.rsplit("|", 1)[0] == grp and v[f] is not None] for f in ("reported", "first")); put("F", grp, "median_reported", float(np.median(a))); put("F", grp, "median_first", float(np.median(b))); put("F", grp, "found_reported", len(a)); put("F", grp, "found_first", len(b))
    if "G" in PARTS:
        for M in (6, 8, 12, 20, 30, 50): put("G", str(M), "factor", float(student.ppf(.975, M - 1) / 1.96 * np.sqrt(M / (M - 1))))
    if "H" in PARTS:
        nB = 13760; b = 19 / nB; put("H", "b_conf", "chance_of_falling_short", float(binom.cdf(18, nB, b))); grid = np.arange(b, 0.02, 1e-6); put("H", "exact 95 percent", "rate", float(grid[np.argmax(binom.cdf(18, nB, grid) <= .05)]))
    with open(os.path.join(HERE, "results", "n14_summary%s.csv" % tag), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["part", "setting", "quantity", "value"]); w.writeheader(); w.writerows(rows)
    log("%s  N14 end. wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
