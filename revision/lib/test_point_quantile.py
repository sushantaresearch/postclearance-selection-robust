"""The weighted split-conformal quantile of Tibshirani et al. (2019) with the weight of the test point.

q_exact(scores, w, wx): for every weight in wx (one per new declaration), the smallest calibration score at which the
calibration weight up to that score reaches level * (sum of the calibration weights + wx). The weight wx sits on a score of
plus infinity, so the result is infinite where the calibration weights are too small.
Used by N15 and N16. The older function seps_r1_lib.wq leaves the weight of the test point out.
Made by AI (Claude, model Opus 5.6) on 26 Dec 2026.
"""
import numpy as np


def q_exact(scores, w, wx, level=0.9):
    scores, w, wx = np.asarray(scores, float), np.asarray(w, float), np.atleast_1d(np.asarray(wx, float))
    if len(scores) == 0: return np.full(len(wx), np.inf)
    o = np.argsort(scores); s, c = scores[o], np.cumsum(w[o]); k = np.searchsorted(c, level * (c[-1] + wx) - 1e-12, side="left")
    return np.where(k < len(s), np.append(s, np.inf)[np.minimum(k, len(s))], np.inf)


if __name__ == "__main__":          # check against a direct sum, and against the corrected order statistic for equal weights
    g = np.random.default_rng(0)
    for _ in range(300):
        n = int(g.integers(1, 40)); s = np.round(g.exponential(size=n), 1); w = g.uniform(.2, 9, n); wx = g.uniform(.2, 9, 5)
        for x, q in zip(wx, q_exact(s, w, wx)):
            ok = [v for v in np.sort(s) if w[s <= v].sum() >= .9 * (w.sum() + x) - 1e-12]; assert q == (ok[0] if ok else np.inf)
        k = int(np.ceil(round(.9 * (n + 1), 9))); assert q_exact(s, np.ones(n), [1.0])[0] == (np.sort(s)[k - 1] if k <= n else np.inf)
    print("test_point_quantile: all checks passed")
