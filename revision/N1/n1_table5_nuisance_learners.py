"""N1b: Table 8 of the paper (Table 5 of the first version; nuisance learners), rebuilt.

The table gives the percent bias of three estimators in the realistic regime
(N = 40,000, 8 seeds) when the two nuisance models (audit probability and
outcome model) are fitted with four different learners. The cell that made it
was not kept. A search over seeds and definitions recovered the data seeds (3000 to 3007), the fold seed (i) and the form of
the estimators from the gradient-boosting row and the linear row. The settings
of the two random-forest rows are in no record. They were found by search: a
forest of 200 trees gives the printed forest row, and sigmoid calibration with
3 folds gives the printed calibrated row. All other settings are
the scikit-learn 1.6.1 defaults.

Estimators (as in paper1_backbone.py), all with five-fold cross-fitting and the
audit probability clipped at 0.001:
  clearance IPW    sum(R/e_c over clearance-inspected) / sum(1/e_c over clearance-inspected)
  clearance AIPW   mean( m_c + Dc (R - m_c) / e_c )
  design           mean( m_p + Dp (R - m_p) / e_p )      (post-clearance arm)

Simulation only. No model API is called. API cost: 0.
Usage:  python -u n1_table5_nuisance_learners.py <path to the folder revision> [out folder name, default N1] [learner keys, comma list]

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026.
"""
import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import seps_r1_lib as L  # noqa: E402

N = 40000
SEEDS = 8
BASE = 3000

SETTINGS = dict(
    hgb=dict(max_iter=120, random_state=0),                         # as everywhere in the paper
    rf=dict(n_estimators=200, random_state=0, n_jobs=-1),           # 200 trees give the June forest row back; other settings are the scikit-learn 1.6.1 defaults (fully grown trees)
    calibration=dict(method="sigmoid", cv=3),                       # sigmoid with 3 folds gives the June calibrated row back (the library default is 5 folds)
    logistic=dict(max_iter=1000),                                   # scikit-learn defaults otherwise (C=1)
    ridge=dict(),                                                   # scikit-learn defaults (alpha=1)
)
if os.environ.get("SEPS_T5_RF"):                                    # only for the documented attempts to recover the June settings
    SETTINGS["rf"].update(json.loads(os.environ["SEPS_T5_RF"]))
if os.environ.get("SEPS_T5_CAL"):
    SETTINGS["calibration"].update(json.loads(os.environ["SEPS_T5_CAL"]))

LEARNERS = {
    "hgb": ("Gradient boosting (HGB)", lambda: HGBC(**SETTINGS["hgb"]), lambda: HGBR(**SETTINGS["hgb"])),
    "rf": ("Random forest", lambda: RandomForestClassifier(**SETTINGS["rf"]), lambda: RandomForestRegressor(**SETTINGS["rf"])),
    "rf_cal": ("Random forest, calibrated",
               lambda: CalibratedClassifierCV(RandomForestClassifier(**SETTINGS["rf"]), **SETTINGS["calibration"]),
               lambda: RandomForestRegressor(**SETTINGS["rf"])),
    "linear": ("Logistic and ridge", lambda: LogisticRegression(**SETTINGS["logistic"]), lambda: Ridge(**SETTINGS["ridge"])),
}
PRINTED = {"hgb": (-52.8, -50.0, +2.6), "rf": (-75.5, -57.9, -1.8), "rf_cal": (-42.2, -54.6, -0.6), "linear": (-55.4, -63.2, +18.7)}
COLS = ["Clearance IPW", "Clearance AIPW", "Design (post-clr)"]


def cf_prob(make, X, D, s):
    p = np.zeros(len(X))
    for tr, te in KFold(5, shuffle=True, random_state=s).split(X):
        p[te] = make().fit(X[tr], D[tr].astype(int)).predict_proba(X[te])[:, 1]
    return np.clip(p, L.EPS, 1 - L.EPS)


def cf_out(make, X, mask, R, s):
    p = np.zeros(len(X))
    for tr, te in KFold(5, shuffle=True, random_state=s).split(X):
        m = mask[tr]
        p[te] = make().fit(X[tr][m], R[tr][m]).predict(X[te])
    return p


def main():
    runs = os.path.abspath(sys.argv[1])
    out = os.path.join(runs, sys.argv[2] if len(sys.argv) > 2 else "N1")
    keys = sys.argv[3].split(",") if len(sys.argv) > 3 else list(LEARNERS)
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    log = L.Log(os.path.join(out, "logs", "n1_table5_log.txt"))
    ck = L.Checkpoint(os.path.join(out, "results", "n1_table5_units.jsonl"))
    L.write_environment(out, os.path.abspath(__file__), extra=dict(settings={k: dict(v) for k, v in SETTINGS.items()}))
    os.replace(os.path.join(out, "environment.json"), os.path.join(out, "environment_table5.json"))
    tag = json.dumps({k: SETTINGS[k] for k in ("rf", "calibration")}, sort_keys=True)
    log("%s  N1b (Table 5) start (API cost 0; spend cap %.2f USD). Settings: %s" % (L.stamp(), L.API_SPEND_CAP_USD, json.dumps(SETTINGS, sort_keys=True)))
    t0 = time.time()

    def unit_key(k, i):
        return ("%s|%d" % (k, i)) if k in ("hgb", "linear") else ("%s|%s|%d" % (k, tag, i))

    for k in keys:
        _, mk_clf, mk_reg = LEARNERS[k]
        for i in range(SEEDS):
            key = unit_key(k, i)
            if ck.has(key):
                continue
            tt = time.time()
            d = L.gen(BASE + i, N, True, True); X, R, Dc, Dp = d["X"], d["R"], d["Dc"], d["Dp"]
            truth = float(R.mean())
            e = cf_prob(mk_clf, X, Dc, i); m = cf_out(mk_reg, X, Dc, R, i)
            ep = cf_prob(mk_clf, X, Dp, i); mp = cf_out(mk_reg, X, Dp, R, i)
            eo = e[Dc]; yo = R[Dc]
            pb = lambda v: float(100 * (v - truth) / truth)
            ck.put(key, {"Clearance IPW": pb(np.sum(yo / eo) / np.sum(1 / eo)),
                         "Clearance AIPW": pb(np.mean(m + Dc * (R - m) / e)),
                         "Design (post-clr)": pb(np.mean(mp + Dp * (R - mp) / ep)),
                         "truth": truth, "share_e_c_clipped_low": float(np.mean(e <= L.EPS)),
                         "share_e_p_clipped_low": float(np.mean(ep <= L.EPS)), "seconds": time.time() - tt})
            log("%s  %s seed %d done (%.0f s)" % (L.stamp(), k, i, time.time() - tt))

    rows = []
    for k in keys:
        U = [ck.get(unit_key(k, i)) for i in range(SEEDS)]
        row = dict(learner=LEARNERS[k][0], key=k, seeds=SEEDS, N=N)
        for j, c in enumerate(COLS):
            m_, h_, _ = L.mean_ci([u[c] for u in U])
            row[c] = m_; row[c + " halfwidth"] = h_; row[c + " printed"] = PRINTED[k][j]
            row[c + " same as printed"] = (("%+.1f" % m_) == ("%+.1f" % PRINTED[k][j]))
        row["design min"] = min(u["Design (post-clr)"] for u in U); row["design max"] = max(u["Design (post-clr)"] for u in U)
        row["share of clearance probabilities clipped at 0.001"] = float(np.mean([u["share_e_c_clipped_low"] for u in U]))
        row["share of post-clearance probabilities clipped at 0.001"] = float(np.mean([u["share_e_p_clipped_low"] for u in U]))
        row["seconds per seed"] = float(np.mean([u["seconds"] for u in U]))
        rows.append(row)

    suffix = "" if len(keys) == len(LEARNERS) and not os.environ.get("SEPS_T5_RF") and not os.environ.get("SEPS_T5_CAL") else "_partial"
    with open(os.path.join(out, "results", "n1_table5_summary%s.csv" % suffix), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({kk: (("%.6g" % v) if isinstance(v, (float, np.floating)) else v) for kk, v in r.items()})
    with open(os.path.join(out, "results", "n1_table5_summary%s.json" % suffix), "w", encoding="utf-8") as f:
        json.dump(dict(settings=SETTINGS, rows=rows), f, indent=1, default=float)

    log("")
    log("N1b SUMMARY. Table 5 rebuilt: percent bias against the realised mean, realistic regime (N=%d, %d seeds, data seeds %d to %d)" % (N, SEEDS, BASE, BASE + SEEDS - 1))
    log("  learner                     clearance IPW      clearance AIPW     design [min, max]                | printed            | probabilities clipped: clearance, post-clearance")
    for r in rows:
        log("  %-26s  %+7.2f (+/-%4.1f)  %+7.2f (+/-%4.1f)  %+6.2f (+/-%4.1f) [%+5.1f, %+5.1f]  | %+6.1f %+6.1f %+6.1f | %.3f, %.3f"
            % (r["learner"], r[COLS[0]], r[COLS[0] + " halfwidth"], r[COLS[1]], r[COLS[1] + " halfwidth"], r[COLS[2]], r[COLS[2] + " halfwidth"],
               r["design min"], r["design max"], r[COLS[0] + " printed"], r[COLS[1] + " printed"], r[COLS[2] + " printed"],
               r["share of clearance probabilities clipped at 0.001"], r["share of post-clearance probabilities clipped at 0.001"]))
    same = sum(r[c + " same as printed"] for r in rows for c in COLS)
    log("  cells equal to the printed table at one decimal: %d of %d" % (same, 3 * len(rows)))
    log("%s  N1b end. total wall %.0f s" % (L.stamp(), time.time() - t0))


if __name__ == "__main__":
    main()
