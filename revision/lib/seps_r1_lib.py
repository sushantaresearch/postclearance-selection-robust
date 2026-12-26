"""Shared code for the analyses N1 to N17 of the revised paper.

Simulation only. No administrative data are used anywhere.

What is here
  gen()            the generator of the archived scripts with optional settings.
                   With every setting at its default it gives exactly the same
                   arrays as gen() in paper1_backbone.py at commit c7950af
                   (checked by test_lib_equivalence.py, array by array).
  cf_clf, cf_reg, msm, gstar, cap, gini
                   copied from paper1_backbone.py; the only change is that the
                   number of folds K is an argument (default 5, as archived).
  wq, q1a          copied from paper1_coverage.py.
  design_aipw()    the design estimator of the paper with its standard error.
  ladder_seed(), uplift_seed(), conformal_a_seed(), cqr_b_seed()
                   one seed of the archived protocols (backbone blocks B and C,
                   coverage parts A and B), returned as plain numbers.
  solve_ap(), pop_rates()
                   audit-rate intercepts by numerical integration.
  Checkpoint       a small append-only store so a restart skips finished work.

Made by AI (Claude, model setting Fable 5.2) on 25 Dec 2026 for the author.
"""
import datetime
import hashlib
import importlib
import json
import multiprocessing
import os
import platform
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.model_selection import KFold

API_SPEND_CAP_USD = 0.0   # no model API is called anywhere
ARCHIVED_COMMIT = "c7950afc7dd43036ffbf81a1ddd5ef768401f481"

EPS = 1e-3
RK = dict(max_iter=120, random_state=0)
RCAP = 80.0
GRID = np.round(np.concatenate([np.arange(1.00, 1.51, 0.02), np.arange(1.55, 3.01, 0.05)]), 3)
AF, AC, AP = -5.6, -2.6, -1.2          # archived intercepts: fraud, clearance inspection, post-clearance audit
ALPHA = 0.10
BAND_LO, BAND_HI = 0.4, 1.2
sig = lambda v: 1 / (1 + np.exp(-v))


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------
def gen(seed, N, confound=True, cold_on=True, rcap=RCAP, a_p=AP, a_f=AF, a_c=AC,
        form="archived", rho=0.5, beta_int=0.5, t_df=3, probit_scale=1.702):
    """Archived generator with optional settings.

    form  "archived"     as in the archived scripts
          "probit"       fraud probability = Phi((index)/probit_scale)
          "interaction"  fraud index gains beta_int * x_val * x_imp
          "correlated"   the three features get pairwise correlation rho
          "heavytail"    duty noise is Student t (t_df), scaled to the same
                         standard deviation (0.9) as the archived normal noise
    rcap  upper limit on recoverable duty; None means no limit.
    Draw order (archived): x_val, x_hs, x_imp, U, Z, fraud, duty noise, Dc, Dp, Db.
    """
    rng = np.random.default_rng(seed)
    x_val = rng.normal(0, 1, N); x_hs = rng.normal(0, 1, N); x_imp = rng.normal(0, 1, N)
    if form == "correlated":
        C = np.full((3, 3), float(rho)); np.fill_diagonal(C, 1.0)
        L = np.linalg.cholesky(C)
        Zm = np.column_stack([x_val, x_hs, x_imp]) @ L.T
        x_val, x_hs, x_imp = Zm[:, 0].copy(), Zm[:, 1].copy(), Zm[:, 2].copy()
    X = np.column_stack([x_val, x_hs, x_imp]); U = rng.normal(0, 1, N); Z = rng.integers(0, 4, N); z = Z - 1.5
    cold = ((x_hs > BAND_LO) & (x_hs < BAND_HI)) if cold_on else np.zeros(N, bool)
    index = a_f + 1.4 * x_val + 1.0 * x_imp + 1.8 * cold + (0.9 if confound else 0.0) * U
    if form == "interaction":
        index = index + beta_int * x_val * x_imp
    if form == "probit":
        from scipy.special import ndtr
        p = ndtr(index / probit_scale)
    else:
        p = sig(index)
    fraud = rng.random(N) < p
    if form == "heavytail":
        noise = 0.9 * rng.standard_t(t_df, N) / np.sqrt(t_df / (t_df - 2.0))
    else:
        noise = rng.normal(0, 0.9, N)
    raw = np.exp(0.0 + 0.9 * x_val + 1.0 * cold + noise)
    R = np.where(fraud, np.clip(raw, 0, rcap), 0.0)
    index_c = a_c + 0.9 * x_val + 0.5 * x_imp + (1.0 if confound else 0.0) * U - 1.2 * z
    e_clr = np.where(cold, 0.0, sig(index_c))
    Dc = rng.random(N) < e_clr
    index_p = a_p + 0.5 * x_val + 0.4 * x_imp + 1.0 * cold
    e_pca = sig(index_p)
    Dp = rng.random(N) < e_pca
    Db = rng.random(N) < 0.20
    return dict(X=X, R=R, Dc=Dc, Dp=Dp, Db=Db, cold=cold, fraud=fraud, U=U,
                e_pca=e_pca, e_clr=e_clr, R_nocap=np.where(fraud, raw, 0.0),
                p_fraud=p, index_f=index, index_c=index_c, index_p=index_p)


# --------------------------------------------------------------------------
# Estimators (copied from paper1_backbone.py; K added as an argument)
# --------------------------------------------------------------------------
def cf_clf(X, D, s, K=5):
    p = np.zeros(len(X))
    for tr, te in KFold(K, shuffle=True, random_state=s).split(X):
        p[te] = HGBC(**RK).fit(X[tr], D[tr].astype(int)).predict_proba(X[te])[:, 1]
    return np.clip(p, EPS, 1 - EPS)


def cf_reg(X, mask, R, s, K=5):
    p = np.zeros(len(X))
    for tr, te in KFold(K, shuffle=True, random_state=s).split(X):
        m = mask[tr]
        p[te] = (HGBR(**RK).fit(X[tr][m], R[tr][m]).predict(X[te]) if m.sum() > 20
                 else (R[mask].mean() if mask.sum() > 0 else 0.0))
    return p


def msm(Ro, eo, G):                                    # ZSB odds-tilt marginal sensitivity model
    o = eo / (1 - eo); whi = 1 + G / o; wlo = 1 + 1 / (G * o); od = np.argsort(Ro); Rs = Ro[od]; H = whi[od]; L = wlo[od]
    clr = np.cumsum(L * Rs); cl = np.cumsum(L); chr_ = np.cumsum(H * Rs); ch = np.cumsum(H)
    Thr = chr_[-1]; Th = ch[-1]; Tlr = clr[-1]; Tl = cl[-1]
    up = max(np.max((clr + (Thr - chr_)) / (cl + (Th - ch))), Thr / Th); lo = min(np.min((chr_ + (Tlr - clr)) / (ch + (Tl - cl))), Tlr / Tl)
    return lo, up


def gstar(Ro, eo, ref):
    for G in GRID:
        lo, hi = msm(Ro, eo, G)
        if lo <= ref <= hi:
            return float(G)
    return None


def cap(score, Rtrue, k):
    n = len(score); pick = np.argsort(-score)[:max(1, int(k * n))]; tot = Rtrue.sum()
    return (Rtrue[pick].sum() / tot) if tot > 0 else 0.0


def gini(a):
    a = np.sort(a); n = len(a)
    return (2 * np.sum(np.arange(1, n + 1) * a) / (n * a.sum()) - (n + 1) / n) if a.sum() > 0 else 0.0


# copied from paper1_coverage.py
def q1a(s, a=ALPHA):
    return np.quantile(s, 1 - a, method="higher") if len(s) > 0 else np.nan


def wq(s, w, lvl):
    if len(s) == 0:
        return np.nan
    o = np.argsort(s)
    s = s[o]
    w = w[o]
    cw = np.cumsum(w)
    cw = cw / cw[-1]
    return s[min(int(np.searchsorted(cw, lvl)), len(s) - 1)]


def design_aipw(X, R, Dp, s, K=5):
    """Cross-fitted post-clearance AIPW (the design estimator) and its
    influence-function standard error. Same nuisances and folds as backbone."""
    e = cf_clf(X, Dp, s, K); m = cf_reg(X, Dp, R, s, K)
    phi = m + Dp * (R - m) / e
    return float(phi.mean()), float(phi.std(ddof=1) / np.sqrt(len(R))), e, m


# --------------------------------------------------------------------------
# One seed of the archived protocols, as plain numbers
# --------------------------------------------------------------------------
def ladder_seed(d, i, K=5, rcap=RCAP):
    """Block B of paper1_backbone.py for one data set d and fold seed i."""
    X = d['X']; R = d['R']; Dc = d['Dc']; Dp = d['Dp']; Db = d['Db']
    truth = R.mean(); anchor = R[Db].mean()
    e = cf_clf(X, Dc, i, K); m = cf_reg(X, Dc, R, i, K); epca = cf_clf(X, Dp, i, K); mpca = cf_reg(X, Dp, R, i, K)
    eo = e[Dc]; yo = R[Dc]
    ipw = np.sum(yo / eo) / np.sum(1 / eo); dr = np.mean(m + Dc * (R - m) / e)
    plug = np.where(Dc, R, mpca).mean()
    phi = mpca + Dp * (R - mpca) / epca; aipw = np.mean(phi); se = phi.std(ddof=1) / np.sqrt(len(R))
    obs = Dc | Dp; lo = (R * obs).sum() / len(R)
    hi = ((R * obs + (~obs) * rcap).sum() / len(R)) if rcap is not None else float("nan")
    pb = lambda v: float(100 * (v - truth) / truth)
    l2, h2 = msm(yo, eo, 2.0)
    return dict(truth=float(truth), naive=pb(yo.mean()), ipw_clr=pb(ipw), aipw_clr=pb(dr), plugin=pb(plug),
                design=pb(aipw), anchor=pb(anchor), design_est=float(aipw), design_se=float(se),
                gstar_clr=gstar(yo, eo, truth), covers_g2=bool(l2 <= truth <= h2),
                manski_lo=pb(lo), manski_hi=(pb(hi) if rcap is not None else None),
                n_dc=int(Dc.sum()), n_dp=int(Dp.sum()), rate_dp=float(Dp.mean()),
                rate_dp_band=(float(Dp[d['cold']].mean()) if d['cold'].any() else None),
                rate_dp_nonband=float(Dp[~d['cold']].mean()))


def uplift_seed(d, i, ks=(0.05,)):
    """Block C of paper1_backbone.py / paper1_policy.py for one data set d
    (made with seed 4000+i) and split seed 10+i. Returns capture shares in percent."""
    X = d['X']; R = d['R']; Dc = d['Dc']; Dp = d['Dp']
    idx = np.arange(len(X)); rng = np.random.default_rng(10 + i); rng.shuffle(idx)
    tr = idx[:len(X) // 2]; te = idx[len(X) // 2:]
    sn = HGBR(**RK).fit(X[tr][Dc[tr]], R[tr][Dc[tr]]).predict(X[te]) if Dc[tr].sum() > 20 else np.zeros(len(te))
    sr = HGBR(**RK).fit(X[tr][Dp[tr]], R[tr][Dp[tr]]).predict(X[te]) if Dp[tr].sum() > 20 else np.zeros(len(te))
    out = dict(n_train_dc=int(Dc[tr].sum()), n_train_dp=int(Dp[tr].sum()),
               n_train_dp_fraud=int((Dp[tr] & (R[tr] > 0)).sum()))
    for k in ks:
        cN = cap(sn, R[te], k); cR = cap(sr, R[te], k)
        tag = f"{int(round(k * 100)):02d}"
        out[f"cap_clr_{tag}"] = float(cN * 100); out[f"cap_design_{tag}"] = float(cR * 100)
        out[f"uplift_{tag}"] = float(100 * (cR - cN) / cN) if cN > 0 else None
    return out


def _split(N, i, f1, f2, base=100):
    idx = np.arange(N); rng = np.random.default_rng(base + i); rng.shuffle(idx)
    return idx[:int(f1 * N)], idx[int(f1 * N):int(f2 * N)], idx[int(f2 * N):]


def conformal_a_seed(d, i, f1=.4, f2=.7):
    """Part A of paper1_coverage.py for one data set d (seed 9000+i), split seed 100+i.
    f1 and f2 are the cumulative shares for training and training+calibration
    (archived: .4 and .7, the 40/30/30 split). Coverage in percent, nominal 90."""
    X, R, Dc, Dp, e_pca, cold = d["X"], d["R"], d["Dc"], d["Dp"], d["e_pca"], d["cold"]
    N = len(R)
    tr, ca, te = _split(N, i, f1, f2)
    mhat = HGBR(max_iter=120, random_state=0).fit(X[tr][Dp[tr]], R[tr][Dp[tr]])
    res = np.abs(R - mhat.predict(X))
    rte = res[te]
    coldte = cold[te]
    out = {}

    def report(key, qpt):
        out[key + "_marg"] = float(np.mean(rte <= qpt) * 100)
        out[key + "_cold"] = float(np.mean(rte[coldte] <= qpt[coldte]) * 100) if coldte.any() else float("nan")
        out[key + "_non"] = float(np.mean(rte[~coldte] <= qpt[~coldte]) * 100) if (~coldte).any() else float("nan")

    q = wq(res[ca][Dc[ca]], np.ones(int(Dc[ca].sum())), 1 - ALPHA)
    report("marg_clr", np.full(len(te), q))
    mP = Dp[ca]
    q = wq(res[ca][mP], 1.0 / e_pca[ca][mP], 1 - ALPHA)
    report("marg_pca_w", np.full(len(te), q))
    qc = wq(res[ca][mP & cold[ca]], np.ones(int((mP & cold[ca]).sum())), 1 - ALPHA)
    qn = wq(res[ca][mP & ~cold[ca]], np.ones(int((mP & ~cold[ca]).sum())), 1 - ALPHA)
    report("mond_pca", np.where(coldte, qc, qn))
    out["mond_pca_ncold"] = int((mP & cold[ca]).sum())
    out["mond_pca_qcold"] = float(qc); out["mond_pca_qnon"] = float(qn)
    mC = Dc[ca]
    ncoldC = int((mC & cold[ca]).sum())
    qnC = wq(res[ca][mC & ~cold[ca]], np.ones(int((mC & ~cold[ca]).sum())), 1 - ALPHA)
    qcC = wq(res[ca][mC & cold[ca]], np.ones(ncoldC), 1 - ALPHA) if ncoldC > 0 else np.nan
    report("mond_clr", np.where(coldte, qcC, qnC))
    out["mond_clr_ncold"] = ncoldC
    out["n_train_dp"] = int(Dp[tr].sum()); out["n_cal_dp"] = int(mP.sum()); out["n_test"] = int(len(te))
    return out


def cqr_b_seed(d, i, f1=.4, f2=.7, levels=(1.00, 0.90, 0.80, 0.70, 0.60, 0.50)):
    """Part B of paper1_coverage.py for one data set d (seed 9000+i), split seed 100+i."""
    X, R, Dp, cold = d["X"], d["R"], d["Dp"], d["cold"]
    N = len(R)
    tr, ca, te = _split(N, i, f1, f2)
    Xtr, Rtr = X[tr][Dp[tr]], R[tr][Dp[tr]]
    mhat = HGBR(max_iter=120, random_state=0).fit(Xtr, Rtr)
    qlo = HGBR(loss="quantile", quantile=ALPHA / 2, max_iter=120, random_state=0).fit(Xtr, Rtr)
    qhi = HGBR(loss="quantile", quantile=1 - ALPHA / 2, max_iter=120, random_state=0).fit(Xtr, Rtr)
    lo_ca = qlo.predict(X[ca])
    hi_ca = qhi.predict(X[ca])
    E = np.maximum(lo_ca - R[ca], R[ca] - hi_ca)
    mP = Dp[ca]
    c_cold = q1a(E[mP & cold[ca]])
    c_non = q1a(E[mP & ~cold[ca]])
    lo_te = qlo.predict(X[te])
    hi_te = qhi.predict(X[te])
    c_te = np.where(cold[te], c_cold, c_non)
    L = lo_te - c_te
    Ut = hi_te + c_te
    cov = (R[te] >= L) & (R[te] <= Ut)
    coldte = cold[te]
    width = Ut - L
    err = np.abs(R[te] - mhat.predict(X[te]))
    order = np.argsort(width)
    totduty = R[te].sum()
    out = dict(cov_cold=float(np.mean(cov[coldte]) * 100), cov_non=float(np.mean(cov[~coldte]) * 100),
               cov_marg=float(np.mean(cov) * 100), med_width=float(np.median(width)),
               ncold_cal=int((mP & cold[ca]).sum()))
    for lv in levels:
        k = int(lv * len(te))
        keep = order[:k]
        abst = order[k:]
        tag = f"{int(round(lv * 100)):03d}"
        out[f"mae_{tag}"] = float(np.mean(err[keep]))
        out[f"defer_duty_{tag}"] = float(100 * R[te][abst].sum() / totduty) if len(abst) > 0 else 0.0
    return out


# --------------------------------------------------------------------------
# Audit-rate intercepts by numerical integration (independent features only)
# --------------------------------------------------------------------------
def _phi(x):
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def pop_rates(a_p, cold_on=True, n_nodes=200):
    """Population post-clearance audit rates for intercept a_p in the archived
    generator: overall, inside the band, outside the band. The audit logit is
    a_p + 0.5*x_val + 0.4*x_imp + 1.0*band with independent standard normal
    features, so 0.5*x_val + 0.4*x_imp is normal with variance 0.41."""
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)      # weight exp(-x^2/2)
    w = w / w.sum()
    s = np.sqrt(0.5 ** 2 + 0.4 ** 2)
    out_rate = float(np.sum(w * sig(a_p + s * x)))
    in_rate = float(np.sum(w * sig(a_p + 1.0 + s * x)))
    pi_b = (_phi(BAND_HI) - _phi(BAND_LO)) if cold_on else 0.0
    return dict(overall=pi_b * in_rate + (1 - pi_b) * out_rate, band=in_rate, nonband=out_rate, band_share=pi_b)


def solve_ap(target, cold_on=True, lo=-12.0, hi=6.0, tol=1e-12):
    """Intercept a_p whose population audit rate equals target (bisection)."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if pop_rates(mid, cold_on)["overall"] < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def pop_mean_R(confound=True, cold_on=True, n_chunks=40, chunk=1_000_000, seed0=900000, **kw):
    """Population mean of recoverable duty, E[R], by simulation: the mean of
    n_chunks independent samples of size chunk (seeds seed0, seed0+1, ...).
    Returns (mean, standard error of that mean, number of draws)."""
    means = np.array([gen(seed0 + j, chunk, confound, cold_on, **kw)["R"].mean() for j in range(n_chunks)])
    return float(means.mean()), float(means.std(ddof=1) / np.sqrt(n_chunks)), int(n_chunks * chunk)


# --------------------------------------------------------------------------
# Small helpers: summary statistics, checkpoint store, environment record
# --------------------------------------------------------------------------
def mean_ci(a):
    """Mean and the archived half-width 1.96*SD/sqrt(n) (SD with ddof=0, as in the archived scripts)."""
    a = np.asarray([x for x in a if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if len(a) == 0:
        return float("nan"), float("nan"), 0
    return float(a.mean()), float(1.96 * a.std() / np.sqrt(len(a))), int(len(a))


def nanmean(a):
    a = [x for x in a if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(a)) if a else float("nan")


class Checkpoint:
    """Append-only JSON-lines store. A unit is finished when its line is on disk."""

    def __init__(self, path):
        self.path = path
        self.done = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:      # a torn last line after a crash: redo that unit
                        continue
                    self.done[rec["key"]] = rec["value"]

    def has(self, key):
        return key in self.done

    def get(self, key):
        return self.done[key]

    def put(self, key, value):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(key=key, value=value), sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.done[key] = value


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_environment(out_dir, script_path, extra=None):
    env = dict(made_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               python=sys.version.split()[0], platform=platform.platform(),
               cpus=multiprocessing.cpu_count(),
               threads_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
               packages={}, archived_commit=ARCHIVED_COMMIT, api_cost_usd=0.0, api_spend_cap_usd=API_SPEND_CAP_USD,
               script=os.path.basename(script_path), script_sha256=sha256_file(script_path),
               lib_sha256=sha256_file(os.path.abspath(__file__)))
    for mod in ("numpy", "sklearn", "scipy", "matplotlib", "joblib", "threadpoolctl"):
        try:
            env["packages"][mod] = importlib.import_module(mod).__version__
        except Exception as e:
            env["packages"][mod] = "MISSING (%s)" % type(e).__name__
    if extra:
        env.update(extra)
    with open(os.path.join(out_dir, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, indent=1)
    return env


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Log:
    """Print and append to a log file."""

    def __init__(self, path):
        self.path = path

    def __call__(self, text=""):
        print(text, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(text + "\n")
