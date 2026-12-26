"""N8: sharp bounds under the marginal sensitivity model, beside the weight-tilt
bounds of the released code. The intervals are defined in Proposition 3 of the paper.

Simulation only. No model API is called. API cost: 0.
Usage:  python -u run_n8.py <path to the folder revision> [out folder name, default N8]
        python -u run_n8.py --selftest
Finished units are kept in results/n8_units.jsonl; a re-run skips them.

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import seps_r1_lib as L  # noqa: E402

SEEDS = 12
N = 60000
SMOKE = bool(os.environ.get("SEPS_SMOKE"))
if SMOKE:
    SEEDS, N = 2, 8000
LAMS = [0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0]
G_FIX = [1.25, 1.5, 1.65, 2.0, 3.0]
REGIMES = [("benign", False, False), ("confounded", True, False), ("realistic", True, True)]
GRID = [float(g) for g in L.GRID]


# --------------------------------------------------------------------------
# Generator with a leak of the hidden variable (copied from paper1_ignorability.py)
# --------------------------------------------------------------------------
def gen_leak(seed, N, lam):
    sig = L.sig
    rng = np.random.default_rng(seed)
    x_val = rng.normal(0, 1, N); x_hs = rng.normal(0, 1, N); x_imp = rng.normal(0, 1, N)
    X = np.column_stack([x_val, x_hs, x_imp]); U = rng.normal(0, 1, N); Z = rng.integers(0, 4, N); z = Z - 1.5
    cold = ((x_hs > 0.4) & (x_hs < 1.2))
    p = sig(-5.6 + 1.4 * x_val + 1.0 * x_imp + 1.8 * cold + 0.9 * U); fraud = rng.random(N) < p
    R = np.where(fraud, np.clip(np.exp(0.0 + 0.9 * x_val + 1.0 * cold + rng.normal(0, 0.9, N)), 0, L.RCAP), 0.0)
    Dc = rng.random(N) < np.where(cold, 0.0, sig(-2.6 + 0.9 * x_val + 0.5 * x_imp + 1.0 * U - 1.2 * z))
    Dp = rng.random(N) < sig(-1.2 + 0.5 * x_val + 0.4 * x_imp + 1.0 * cold + lam * U)
    return dict(X=X, R=R, Dp=Dp, Dc=Dc, U=U, cold=cold)


# --------------------------------------------------------------------------
# Sharp bounds
# --------------------------------------------------------------------------
def h_upper(R, q, G):
    return q + G * np.maximum(R - q, 0.0) - np.maximum(q - R, 0.0) / G


def h_lower(R, q, G):
    return q + np.maximum(R - q, 0.0) / G - G * np.maximum(q - R, 0.0)


def sharp_side(X, R, D, e, fold_seed, G, side, K=5, rcap=L.RCAP):
    """Cross-fitted estimate of one end of the sharp interval for E[R] at strength G.
    side = 'upper' or 'lower'. e = cross-fitted audit probabilities (same folds).
    Returns (estimate, standard error, share of held-out rows with fitted quantile above zero)."""
    level = G / (1.0 + G) if side == "upper" else 1.0 / (1.0 + G)
    hfun = h_upper if side == "upper" else h_lower
    n = len(R)
    rho = np.zeros(n); Hval = np.zeros(n); qpos = np.zeros(n, bool)
    for tr, te in KFold(K, shuffle=True, random_state=fold_seed).split(X):
        a = D[tr]
        Xa, Ra = X[tr][a], R[tr][a]
        qm = HGBR(loss="quantile", quantile=level, **L.RK).fit(Xa, Ra)
        q_tr = np.clip(qm.predict(Xa), 0.0, rcap)
        rm = HGBR(**L.RK).fit(Xa, hfun(Ra, q_tr, G))
        q_te = np.clip(qm.predict(X[te]), 0.0, rcap)
        rho[te] = rm.predict(X[te])
        Hval[te] = hfun(R[te], q_te, G)
        qpos[te] = q_te > 1e-12
    psi = D * R + (~D) * rho + D * ((1.0 - e) / e) * (Hval - rho)
    return float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(n)), float(qpos.mean())


def simple_parts(R, D, e, m):
    """Audited part A = mean(D R) and the estimate Bq of the unaudited part E[(1-D) R]
    under ignorability (augmented form). The simple interval is [A + Bq/G, A + G*Bq]."""
    A = float(np.mean(D * R))
    Bq = float(np.mean((~D) * m + D * ((1.0 - e) / e) * (R - m)))
    return A, Bq


def gstar_simple(A, Bq, truth):
    for G in GRID:
        if A + Bq / G <= truth <= A + G * Bq:
            return G
    return None


def gstar_sharp(X, R, D, e, fold_seed, truth, point):
    """Smallest Gamma on the archived grid at which the sharp interval contains truth.
    Found by bisection on the grid index (the interval widens with Gamma). The side
    that has to move is the lower end if the point estimate is above truth, else the upper end.
    Returns (Gamma or None, number of evaluations, [lower, upper] at the answer)."""
    side = "lower" if truth <= point else "upper"
    evals = {}

    def covers(idx):
        if idx not in evals:
            G = GRID[idx]
            if G == 1.0:
                evals[idx] = point
            else:
                evals[idx] = sharp_side(X, R, D, e, fold_seed, G, side)[0]
        v = evals[idx]
        return (v <= truth) if side == "lower" else (v >= truth)

    lo, hi = 0, len(GRID) - 1
    if covers(lo):
        return GRID[lo], len(evals), None
    if not covers(hi):
        return None, len(evals), None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if covers(mid):
            hi = mid
        else:
            lo = mid
    G = GRID[hi]
    other = "upper" if side == "lower" else "lower"
    o = sharp_side(X, R, D, e, fold_seed, G, other)[0]
    both = [evals[hi], o] if side == "lower" else [o, evals[hi]]
    return G, len(evals), [float(both[0]), float(both[1])]


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------
def selftest(log=print):
    from scipy.optimize import linprog
    worst = 0.0
    cases = [("90% zeros", [0.0, 1.0, 3.0, 10.0], [0.90, 0.05, 0.03, 0.02]),
             ("97% zeros", [0.0, 2.0, 8.0, 40.0], [0.97, 0.015, 0.01, 0.005]),
             ("50% zeros", [0.0, 1.0, 2.0, 6.0], [0.50, 0.25, 0.15, 0.10])]
    for name, vals, probs in cases:
        r = np.array(vals); p = np.array(probs); mu = float(p @ r)
        for G in (1.5, 2.0, 3.0):
            # linear programme over the weights w_j in [1/G, G] with sum p_j w_j = 1
            up = -linprog(-(p * r), A_eq=[p], b_eq=[1.0], bounds=[(1 / G, G)] * len(r), method="highs").fun
            lo = linprog(p * r, A_eq=[p], b_eq=[1.0], bounds=[(1 / G, G)] * len(r), method="highs").fun
            # closed form: value at the quantile (the minimum, or maximum, over q is reached at a support point)
            fu = min(float(p @ h_upper(r, q, G)) for q in r)
            fl = max(float(p @ h_lower(r, q, G)) for q in r)
            # quantile levels
            cdf = np.cumsum(p)
            q_up = r[np.searchsorted(cdf, G / (1 + G) - 1e-12)]
            q_lo = r[np.searchsorted(cdf, 1 / (1 + G) - 1e-12)]
            fu_q = float(p @ h_upper(r, q_up, G)); fl_q = float(p @ h_lower(r, q_lo, G))
            pos = float(p[r > 0].sum())
            simple_up_ok = pos <= 1 / (1 + G) + 1e-12
            simple_lo_ok = pos <= G / (1 + G) + 1e-12
            d = max(abs(up - fu), abs(lo - fl), abs(up - fu_q), abs(lo - fl_q))
            if simple_up_ok:
                d = max(d, abs(up - G * mu))
            if simple_lo_ok:
                d = max(d, abs(lo - mu / G))
            worst = max(worst, d)
            log("  %-9s Gamma %.1f  LP [%.6f, %.6f]  closed form [%.6f, %.6f]  simple form [%.6f, %.6f] exact: lower %s upper %s  largest difference %.1e"
                % (name, G, lo, up, fl_q, fu_q, mu / G, G * mu, "yes" if simple_lo_ok else "no", "yes" if simple_up_ok else "no", d))
    # collapse at Gamma = 1 on a small simulated sample
    d = L.gen(123, 6000, True, True)
    e = L.cf_clf(d["X"], d["Dp"], 0); m = L.cf_reg(d["X"], d["Dp"], d["R"], 0)
    aipw = float(np.mean(m + d["Dp"] * (d["R"] - m) / e))
    u1 = sharp_side(d["X"], d["R"], d["Dp"], e, 0, 1.0, "upper")[0]
    l1 = sharp_side(d["X"], d["R"], d["Dp"], e, 0, 1.0, "lower")[0]
    A, Bq = simple_parts(d["R"], d["Dp"], e, m)
    c = max(abs(u1 - aipw), abs(l1 - aipw), abs(A + Bq - aipw))
    worst = max(worst, c)
    log("  Gamma = 1: design estimate %.12f  sharp lower %.12f  upper %.12f  simple %.12f  largest difference %.1e" % (aipw, l1, u1, A + Bq, c))
    # generator with leak 0 equals the library generator
    g0 = gen_leak(7000, 4000, 0.0); g1 = L.gen(7000, 4000, True, True)
    same = all(np.array_equal(g0[k], g1[k]) for k in ("X", "R", "Dp", "Dc", "U"))
    log("  generator with leak 0 equals the library generator (X, R, Dp, Dc, U): %s" % same)
    ok = (worst < 1e-9) and same
    log("  SELF-TEST %s (largest difference %.1e)" % ("PASS" if ok else "FAIL", worst))
    return ok, worst


# --------------------------------------------------------------------------
def unit(X, R, D, fold_seed, truth, extra=None, with_fixed=True):
    t0 = time.time()
    e = L.cf_clf(X, D, fold_seed); m = L.cf_reg(X, D, R, fold_seed)
    point = float(np.mean(m + D * (R - m) / e))
    Ro, eo = R[D], e[D]
    A, Bq = simple_parts(R, D, e, m)
    out = dict(truth=float(truth), point=point, err_pct=100 * (point - truth) / truth,
               gstar_tilt=L.gstar(Ro, eo, truth), gstar_simple=gstar_simple(A, Bq, truth),
               A=A, Bq=Bq, n_audited=int(D.sum()))
    gs, nev, both = gstar_sharp(X, R, D, e, fold_seed, truth, point)
    out.update(gstar_sharp=gs, gstar_sharp_evals=nev, gstar_sharp_interval=both)
    if with_fixed:
        fx = {}
        for G in G_FIX:
            tl, tu = L.msm(Ro, eo, G)
            su, su_se, qpos_u = sharp_side(X, R, D, e, fold_seed, G, "upper")
            sl, sl_se, qpos_l = sharp_side(X, R, D, e, fold_seed, G, "lower")
            fx["%.2f" % G] = dict(tilt_lo=float(tl), tilt_hi=float(tu), sharp_lo=sl, sharp_hi=su,
                                  sharp_lo_se=sl_se, sharp_hi_se=su_se,
                                  simple_lo=A + Bq / G, simple_hi=A + G * Bq,
                                  qpos_upper=qpos_u, qpos_lower=qpos_l)
        out["fixed"] = fx
    if extra:
        out.update(extra)
    out["seconds"] = time.time() - t0
    return out


def pct(v, truth):
    return 100.0 * (v - truth) / truth


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        ok, _ = selftest()
        sys.exit(0 if ok else 1)
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N8")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n8_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n8_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__))
    log("%s  N8 start (API cost 0; spend cap %.2f USD)" % (L.stamp(), L.API_SPEND_CAP_USD))
    if SMOKE:
        log("SMOKE TEST: reduced sample sizes and seeds. These numbers are NOT results.")
    t0 = time.time()

    log("S. self-test")
    ok, worst = selftest(log)
    if not ok:
        log("self-test failed; stopping")
        sys.exit(1)

    log("D. post-clearance arm with a leak of the hidden variable, N=%d, %d seeds" % (N, SEEDS))
    for lam in LAMS:
        for i in range(SEEDS):
            key = "D|%.2f|%d" % (lam, i)
            if not ck.has(key):
                d = gen_leak(7000 + i, N, lam)
                X, R, Dp, U = d["X"], d["R"], d["Dp"], d["U"]
                ck.put(key, unit(X, R, Dp, i, float(R.mean()), extra=dict(dU=float(U[Dp].mean() - U[~Dp].mean()))))
        log("%s  leak %.2f done (elapsed %.0f s)" % (L.stamp(), lam, time.time() - t0))

    log("C. clearance arm, N=%d, %d seeds" % (N, SEEDS))
    for tag, cf, cold_on in REGIMES:
        for i in range(SEEDS):
            key = "C|%s|%d" % (tag, i)
            if not ck.has(key):
                d = L.gen(3000 + i, N, cf, cold_on)
                ck.put(key, unit(d["X"], d["R"], d["Dc"], i, float(d["R"].mean()), with_fixed=(tag != "realistic")))
        log("%s  regime %s done (elapsed %.0f s)" % (L.stamp(), tag, time.time() - t0))

    # ---------------- summary ----------------
    def med_range(vals):
        v = [x for x in vals if x is not None]
        if not v:
            return "none on the grid", None, None, None, 0
        return "%.2f [%.2f to %.2f]" % (np.median(v), min(v), max(v)), float(np.median(v)), float(min(v)), float(max(v)), len(v)

    rowsD = []
    for lam in LAMS:
        U_ = [ck.get("D|%.2f|%d" % (lam, i)) for i in range(SEEDS)]
        em, eh, _ = L.mean_ci([u["err_pct"] for u in U_])
        row = dict(leak=lam, seeds=SEEDS, design_bias_mean=em, design_bias_halfwidth=eh,
                   hidden_tilt=float(np.mean([u["dU"] for u in U_])))
        for nm in ("tilt", "simple", "sharp"):
            txt, med, mn, mx, k = med_range([u["gstar_" + nm] for u in U_])
            row.update({"gstar_%s" % nm: txt, "gstar_%s_median" % nm: med, "gstar_%s_min" % nm: mn,
                        "gstar_%s_max" % nm: mx, "gstar_%s_found" % nm: k})
        for G in G_FIX:
            g = "%.2f" % G
            for nm in ("tilt", "sharp", "simple"):
                lo = [pct(u["fixed"][g][nm + "_lo"], u["truth"]) for u in U_]
                hi = [pct(u["fixed"][g][nm + "_hi"], u["truth"]) for u in U_]
                cov = sum(1 for u in U_ if u["fixed"][g][nm + "_lo"] <= u["truth"] <= u["fixed"][g][nm + "_hi"])
                row.update({"%s_lo_%s" % (nm, g): float(np.mean(lo)), "%s_hi_%s" % (nm, g): float(np.mean(hi)),
                            "%s_cover_%s" % (nm, g): cov})
            row["qpos_upper_%s" % g] = float(np.mean([u["fixed"][g]["qpos_upper"] for u in U_]))
            row["qpos_lower_%s" % g] = float(np.mean([u["fixed"][g]["qpos_lower"] for u in U_]))
        rowsD.append(row)

    rowsC = []
    for tag, cf, cold_on in REGIMES:
        U_ = [ck.get("C|%s|%d" % (tag, i)) for i in range(SEEDS)]
        em, eh, _ = L.mean_ci([u["err_pct"] for u in U_])
        row = dict(regime=tag, seeds=SEEDS, clearance_aipw_bias_mean=em, clearance_aipw_bias_halfwidth=eh)
        for nm in ("tilt", "simple", "sharp"):
            txt, med, mn, mx, k = med_range([u["gstar_" + nm] for u in U_])
            row.update({"gstar_%s" % nm: txt, "gstar_%s_median" % nm: med, "gstar_%s_min" % nm: mn,
                        "gstar_%s_max" % nm: mx, "gstar_%s_found" % nm: k})
        rowsC.append(row)

    for name, rows in (("n8_summary_design_arm.csv", rowsD), ("n8_summary_clearance_arm.csv", rowsC)):
        with open(os.path.join(out, "results", name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
            for r in rows:
                w.writerow({k: (("%.6g" % v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    with open(os.path.join(out, "results", "n8_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(selftest_largest_difference=worst, design_arm=rowsD, clearance_arm=rowsC, G_FIX=G_FIX, LAMS=LAMS,
                       N=N, seeds=SEEDS), f, indent=1, default=float)

    log("")
    log("N8 SUMMARY  (N=%d, %d seeds; 'truth' is the mean realised in each replicate; intervals in percent of that mean)" % (N, SEEDS))
    log("D1. post-clearance arm: breakdown value = smallest Gamma on the grid whose interval contains the truth; median [min to max] over seeds")
    log("  leak   design bias %     hidden tilt   weight-tilt (released)     simple closed form        sharp (quantile model)")
    for r in rowsD:
        log("  %.2f   %+6.1f +/- %4.1f   %+.3f        %-24s  %-24s  %-24s"
            % (r["leak"], r["design_bias_mean"], r["design_bias_halfwidth"], r["hidden_tilt"], r["gstar_tilt"], r["gstar_simple"], r["gstar_sharp"]))
    log("D2. post-clearance arm: mean interval ends (percent of truth) and how many of %d seeds contain the truth" % SEEDS)
    for G in G_FIX:
        g = "%.2f" % G
        log("  Gamma %s" % g)
        log("    leak   weight-tilt [lo, hi] covers     sharp [lo, hi] covers          simple [lo, hi] covers       share of rows with fitted quantile > 0: upper, lower")
        for r in rowsD:
            log("    %.2f   [%+7.1f, %+7.1f] %2d/%d      [%+7.1f, %+7.1f] %2d/%d      [%+7.1f, %+7.1f] %2d/%d      %.4f, %.4f"
                % (r["leak"], r["tilt_lo_" + g], r["tilt_hi_" + g], r["tilt_cover_" + g], SEEDS,
                   r["sharp_lo_" + g], r["sharp_hi_" + g], r["sharp_cover_" + g], SEEDS,
                   r["simple_lo_" + g], r["simple_hi_" + g], r["simple_cover_" + g], SEEDS,
                   r["qpos_upper_" + g], r["qpos_lower_" + g]))
    log("C. clearance arm: breakdown value, median [min to max] over seeds (realistic regime: audit probability is zero on the band, so the model does not hold there)")
    log("  regime       clearance AIPW bias %   weight-tilt (released)     simple closed form        sharp (quantile model)")
    for r in rowsC:
        log("  %-11s  %+6.1f +/- %4.1f        %-24s  %-24s  %-24s"
            % (r["regime"], r["clearance_aipw_bias_mean"], r["clearance_aipw_bias_halfwidth"], r["gstar_tilt"], r["gstar_simple"], r["gstar_sharp"]))
    secs = [ck.get(k)["seconds"] for k in ck.done if k[:2] in ("D|", "C|")]
    log("units: %d; mean seconds per unit %.1f" % (len(secs), float(np.mean(secs))))
    log("%s  N8 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
