"""Check that seps_r1_lib.py gives exactly what the archived scripts give.

The archived scripts are plain scripts, so they cannot be imported without
running them. This test reads their source, keeps only the imports, the
constant assignments and the function definitions, and runs those. It then
compares, array by array:
  1. gen() of the library (all settings at default) with gen() of
     paper1_backbone.py, paper1_policy.py and paper1_coverage.py;
  2. cf_clf, cf_reg, msm, gstar, cap, gini with the backbone versions;
  3. wq, q1a with the coverage versions.
It also checks the audit-rate formulas against a large simulated sample.

Usage:  python test_lib_equivalence.py <path to the folder revision>
Writes  lib/test_lib_equivalence_result.txt

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import ast
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import seps_r1_lib as L  # noqa: E402


def load_functions(path):
    """Imports, simple top-level assignments and function definitions of a script."""
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            keep.append(node)
        elif isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            # constants and one-line helpers only; no loops, no results
            if names and all(n in ("N", "SEEDS", "EPS", "RK", "RCAP", "GRID", "sig", "ALPHA", "QUICK") for n in names):
                keep.append(node)
    mod = ast.Module(body=keep, type_ignores=[])
    ns = {"__name__": "archived"}
    exec(compile(mod, path, "exec"), ns)
    return ns


def main():
    runs = os.path.abspath(sys.argv[1])
    code = os.path.join(runs, "code_archived_c7950af")
    out = []
    ok_all = True

    def check(name, cond):
        nonlocal ok_all
        ok_all = ok_all and bool(cond)
        out.append("%s  %s" % ("PASS" if cond else "FAIL", name))
        print(out[-1], flush=True)

    sys.argv = [sys.argv[0]]                       # the archived scripts read argv at import
    bb = load_functions(os.path.join(code, "paper1_backbone.py"))
    po = load_functions(os.path.join(code, "paper1_policy.py"))
    co = load_functions(os.path.join(code, "paper1_coverage.py"))

    # 1. generator
    for seed, N in ((3000, 60000), (4007, 60000), (9003, 40000), (7001, 40000), (5011, 20000)):
        for cf, cold_on in ((False, False), (True, False), (True, True)):
            a = bb["gen"](seed, N, cf, cold_on)
            b = L.gen(seed, N, cf, cold_on)
            same = all(np.array_equal(a[k], b[k]) for k in ("X", "R", "Dc", "Dp", "Db", "cold", "fraud"))
            check("gen == backbone gen, seed %d N %d confound %s band %s" % (seed, N, cf, cold_on), same)
            a2 = po["gen"](seed, N, cf, cold_on)
            same2 = all(np.array_equal(a2[k], b[k]) for k in ("X", "R", "Dc", "Dp", "Db", "cold", "fraud"))
            check("gen == policy gen,   seed %d N %d confound %s band %s" % (seed, N, cf, cold_on), same2)
        c = co["gen"](seed, N)
        b = L.gen(seed, N, True, True)
        same3 = all(np.array_equal(c[k], b[k]) for k in ("X", "R", "Dc", "Dp", "e_pca", "cold"))
        check("gen == coverage gen, seed %d N %d (realistic)" % (seed, N), same3)

    # the optional settings leave everything else alone
    d0 = L.gen(3001, 60000); d1 = L.gen(3001, 60000, a_p=-3.0); d2 = L.gen(3001, 60000, rcap=40.0); d3 = L.gen(3001, 60000, rcap=None)
    check("a_p changes only Dp and e_pca", all(np.array_equal(d0[k], d1[k]) for k in ("X", "R", "Dc", "Db", "cold", "fraud", "U"))
          and not np.array_equal(d0["Dp"], d1["Dp"]))
    check("rcap changes only R", all(np.array_equal(d0[k], d2[k]) for k in ("X", "Dc", "Dp", "Db", "cold", "fraud", "U", "R_nocap"))
          and np.array_equal(d2["R"], np.minimum(d0["R_nocap"], 40.0)) and np.array_equal(d3["R"], d0["R_nocap"])
          and np.array_equal(d0["R"], np.minimum(d0["R_nocap"], 80.0)))

    # 2. estimators, on one realistic data set
    d = L.gen(3000, 20000, True, True)
    X, R, Dc, Dp = d["X"], d["R"], d["Dc"], d["Dp"]
    e_a = bb["cf_clf"](X, Dp, 0); e_b = L.cf_clf(X, Dp, 0)
    m_a = bb["cf_reg"](X, Dp, R, 0); m_b = L.cf_reg(X, Dp, R, 0)
    check("cf_clf == backbone cf_clf (K=5)", np.array_equal(e_a, e_b))
    check("cf_reg == backbone cf_reg (K=5)", np.array_equal(m_a, m_b))
    ec = L.cf_clf(X, Dc, 0); yo = R[Dc]; eo = ec[Dc]
    check("msm == backbone msm", bb["msm"](yo, eo, 1.5) == L.msm(yo, eo, 1.5))
    ga = bb["gstar"](yo, eo, R.mean()); gb = L.gstar(yo, eo, R.mean())
    check("gstar == backbone gstar (%s)" % ga, (ga is None and gb is None) or (ga is not None and gb is not None and float(ga) == float(gb)))
    check("cap == backbone cap", bb["cap"](m_b, R, 0.05) == L.cap(m_b, R, 0.05))
    check("gini == backbone gini", bb["gini"](R[R > 0]) == L.gini(R[R > 0]))
    est, se, _, _ = L.design_aipw(X, R, Dp, 0)
    check("design_aipw == mean(m + Dp (R - m)/e)", est == float(np.mean(m_a + Dp * (R - m_a) / e_a)))

    # 3. conformal helpers
    rng = np.random.default_rng(1); s = rng.random(500); w = rng.random(500) + 0.1
    check("wq == coverage wq", co["wq"](s.copy(), w.copy(), 0.9) == L.wq(s.copy(), w.copy(), 0.9))
    check("q1a == coverage q1a", co["q1a"](s) == L.q1a(s))

    # 4. one seed of each protocol against the archived arithmetic done by hand
    i = 2
    d = L.gen(4000 + i, 20000, True, True)
    u = L.uplift_seed(d, i)
    X, R, Dc, Dp = d["X"], d["R"], d["Dc"], d["Dp"]
    idx = np.arange(len(X)); rg = np.random.default_rng(10 + i); rg.shuffle(idx)
    tr = idx[:len(X) // 2]; te = idx[len(X) // 2:]
    HGBR = bb["HGBR"]; RK = bb["RK"]
    sn = HGBR(**RK).fit(X[tr][Dc[tr]], R[tr][Dc[tr]]).predict(X[te])
    sr = HGBR(**RK).fit(X[tr][Dp[tr]], R[tr][Dp[tr]]).predict(X[te])
    check("uplift_seed == backbone block C arithmetic",
          u["cap_clr_05"] == bb["cap"](sn, R[te], 0.05) * 100 and u["cap_design_05"] == bb["cap"](sr, R[te], 0.05) * 100)

    # 5. audit-rate formulas against a large simulated sample
    for ap in (L.AP, -3.4, -4.4):
        pr = L.pop_rates(ap)
        rates = []; band = []; non = []
        for s_ in range(20):
            dd = L.gen(800000 + s_, 500000, True, True, a_p=ap)
            rates.append(dd["e_pca"].mean()); band.append(dd["e_pca"][dd["cold"]].mean()); non.append(dd["e_pca"][~dd["cold"]].mean())
        sim = float(np.mean(rates))
        check("pop_rates(a_p=%.2f): formula %.5f vs 10 million simulated %.5f; band %.5f vs %.5f; outside %.5f vs %.5f"
              % (ap, pr["overall"], sim, pr["band"], float(np.mean(band)), pr["nonband"], float(np.mean(non))),
              abs(pr["overall"] - sim) < 3e-4 and abs(pr["band"] - np.mean(band)) < 6e-4 and abs(pr["nonband"] - np.mean(non)) < 3e-4)
    for t in (0.02, 0.05, 0.10, 0.20):
        ap = L.solve_ap(t)
        check("solve_ap(%.2f) = %.6f gives rate %.8f" % (t, ap, L.pop_rates(ap)["overall"]), abs(L.pop_rates(ap)["overall"] - t) < 1e-10)

    out.append("")
    out.append("ALL PASS" if ok_all else "SOME CHECKS FAILED")
    print(out[-1])
    with open(os.path.join(HERE, "test_lib_equivalence_result.txt"), "w", encoding="utf-8") as f:
        f.write("Result of test_lib_equivalence.py, run %s\n" % L.stamp())
        f.write("python %s, numpy %s\n\n" % (sys.version.split()[0], np.__version__))
        f.write("\n".join(out) + "\n")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
