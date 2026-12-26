"""N11: sample size at low audit rates, with estimated and with known audit probability.
See Section 5.5 of the paper. Simulation only. API cost: 0.
Usage:  python -u run_n11.py <path to the folder revision>
Made by AI (Claude, model Opus 5.6) on 25 Dec 2026.
"""
import csv, os, sys, time
import numpy as np
RUNS = os.path.abspath(sys.argv[1]); HERE = os.path.join(RUNS, "N11")
sys.path.insert(0, os.path.join(RUNS, "lib"))
import seps_r1_lib as L          # noqa: E402

SEEDS, NS = 20, (5000, 10000, 20000, 40000, 80000)
RATES = (("29.6", -1.2), ("5", -3.440), ("2", -4.412))
POP_MEAN = 0.2977255260947264    # N3/results/n3_units.jsonl, pop_mean_R (40 million draws)


def gen(seed, N, a_p):           # draw order of paper1_consistency.py: no draws for the clearance arm
    g = np.random.default_rng(seed)
    v = g.normal(0, 1, N); h = g.normal(0, 1, N); m = g.normal(0, 1, N)
    U = g.normal(0, 1, N); g.integers(0, 4, N); cold = (h > 0.4) & (h < 1.2)
    fraud = g.random(N) < L.sig(-5.6 + 1.4 * v + 1.0 * m + 1.8 * cold + 0.9 * U)
    R = np.where(fraud, np.clip(np.exp(0.0 + 0.9 * v + 1.0 * cold + g.normal(0, 0.9, N)), 0, L.RCAP), 0.0)
    e = L.sig(a_p + 0.5 * v + 0.4 * m + 1.0 * cold)
    return np.column_stack([v, h, m]), R, g.random(N) < e, e


def main():
    for s in ("results", "logs"):
        os.makedirs(os.path.join(HERE, s), exist_ok=True)
    log = L.Log(os.path.join(HERE, "logs", "n11_log.txt")); ck = L.Checkpoint(os.path.join(HERE, "results", "n11_units.jsonl"))
    L.write_environment(HERE, os.path.join(HERE, "run_n11.py")); t0 = time.time(); log("%s  N11 start (API cost 0)" % L.stamp())
    out = []
    for lab, ap in RATES:
        for N in NS:
            for i in range(SEEDS):
                key = "%s|%d|%d" % (lab, N, i)
                if ck.has(key):
                    continue
                X, R, D, e = gen(3000 + i, N, ap); m = L.cf_reg(X, D, R, i); eh = L.cf_clf(X, D, i); tr = float(R.mean()); u = dict(truth=tr, audited=int(D.sum()), duty_cases=int((D & (R > 0)).sum()), min_e_hat=float(eh.min()), clipped=int((eh <= L.EPS).sum()))
                for tag, p in (("est", eh), ("known", e)):
                    phi = m + D * (R - m) / p; b = float(phi.mean()); se = float(phi.std(ddof=1) / np.sqrt(N))
                    u.update({tag + "_err": 100 * (b - tr) / tr, tag + "_se": 100 * se / tr, tag + "_sd": float(phi.std(ddof=1)), tag + "_cov": bool(b - 1.96 * se <= tr <= b + 1.96 * se), tag + "_covpop": bool(abs(b - POP_MEAN) <= 1.96 * se)})
                ck.put(key, u)
            q = [ck.get("%s|%d|%d" % (lab, N, i)) for i in range(SEEDS)]; r = dict(rate=lab, N=N, seeds=SEEDS, audited=np.mean([x["audited"] for x in q]), duty_cases=np.mean([x["duty_cases"] for x in q]))
            for tag in ("est", "known"):
                a = np.array([x[tag + "_err"] for x in q]); mm, hw, _ = L.mean_ci(a.tolist())
                r.update({tag + "_mean": mm, tag + "_hw": hw, tag + "_rmse": float(np.sqrt((a ** 2).mean())), tag + "_medabs": float(np.median(np.abs(a))), tag + "_worst": float(a[np.argmax(np.abs(a))]), tag + "_cov": sum(x[tag + "_cov"] for x in q), tag + "_covpop": sum(x[tag + "_covpop"] for x in q), tag + "_sd": float(np.mean([x[tag + "_sd"] for x in q]))})
            out.append(r)
            log("%s rate %4s%% N %6d audits %6.0f with duty %5.0f | estimated e: %+8.1f +/- %6.1f rmse %7.1f med|err| %5.1f pop cover %d/20 sd %.2f real cover %d/20 | known e: %+6.1f +/- %4.1f rmse %5.1f med|err| %5.1f pop cover %d/20"
                % (L.stamp(), lab, N, r["audited"], r["duty_cases"], r["est_mean"], r["est_hw"], r["est_rmse"], r["est_medabs"], r["est_covpop"], r["est_sd"], r["est_cov"], r["known_mean"], r["known_hw"], r["known_rmse"], r["known_medabs"], r["known_covpop"]))
    with open(os.path.join(HERE, "results", "n11_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); [w.writerow({k: ("%.10g" % v if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}) for r in out]
    log("%s  N11 end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
