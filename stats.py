# -*- coding: utf-8 -*-
"""Paired significance tests used for Test A and Test B."""
import numpy as np
from scipy import stats as st


def mcnemar_exact(a, b):
    """a, b: boolean per-query success of two methods. Exact binomial McNemar."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int(np.sum(~a & b)), int(np.sum(a & ~b))
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * st.binom.cdf(min(n01, n10), n, 0.5))
    return {"a_only": n10, "b_only": n01, "p": p}


def wilcoxon(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a, b):
        return {"stat": 0.0, "p": 1.0}
    r = st.wilcoxon(a, b, zero_method="wilcox")
    return {"stat": float(r.statistic), "p": float(r.pvalue)}


def bootstrap_ci(x, n=10000, alpha=0.05, seed=0):
    """Percentile CI of the mean of x (e.g. per-query differences)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def cohen_kappa(y1, y2):
    y1, y2 = np.asarray(y1, int), np.asarray(y2, int)
    po = np.mean(y1 == y2)
    pe = np.mean(y1) * np.mean(y2) + (1 - np.mean(y1)) * (1 - np.mean(y2))
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0
