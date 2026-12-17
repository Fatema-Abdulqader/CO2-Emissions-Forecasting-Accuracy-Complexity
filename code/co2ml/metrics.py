"""Regression metrics and statistical comparison helpers."""
from __future__ import annotations

import numpy as np
from scipy import stats


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / (ss_tot or 1.0)


def mape(y, p, tol=1e-9):
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = np.abs(y) > tol + np.percentile(np.abs(y), 1) * 0.0
    if m.sum() < 5:
        return float("nan")
    return float(100.0 * np.mean(np.abs((y[m] - p[m]) / y[m])))


def medae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.median(np.abs(y - p)))


def smape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = (np.abs(y) + np.abs(p)) / 2.0
    m = d > 0
    return float(100.0 * np.mean(np.abs(y[m] - p[m]) / d[m])) if m.any() else np.nan


def all_metrics(y, p):
    return dict(RMSE=rmse(y, p), MAE=mae(y, p), R2=r2(y, p),
                MAPE=mape(y, p), sMAPE=smape(y, p), MedAE=medae(y, p))


def wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank on paired per-fold errors."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.allclose(a, b):
        return float("nan")
    try:
        return float(stats.wilcoxon(a, b).pvalue)
    except Exception:
        return float("nan")


# ---------------------------------------------------------------------------
# regression-specific residual diagnostics
# ---------------------------------------------------------------------------
def durbin_watson(y, p):
    r = np.asarray(y, float) - np.asarray(p, float)
    return float(np.sum(np.diff(r) ** 2) / (np.sum(r ** 2) or 1.0))


def jarque_bera(y, p):
    r = np.asarray(y, float) - np.asarray(p, float)
    jb = stats.jarque_bera(r)
    return float(jb.statistic), float(jb.pvalue)


def shapiro(y, p, n=2500, seed=0):
    r = np.asarray(y, float) - np.asarray(p, float)
    if len(r) > n:
        rng = np.random.default_rng(seed)
        r = r[rng.choice(len(r), n, replace=False)]
    st, pv = stats.shapiro(r)
    return float(st), float(pv)


def breusch_pagan(y, p):
    """White-style heteroscedasticity test on |residual| vs prediction."""
    r = np.asarray(y, float) - np.asarray(p, float)
    x = np.asarray(p, float)
    if np.std(x) == 0:
        return float("nan"), float("nan")
    rho = stats.spearmanr(np.abs(r), x)
    n = len(r)
    z = rho.statistic * np.sqrt(max(n - 1, 1)) / np.sqrt(max(1 - rho.statistic ** 2, 1e-9))
    pv = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(rho.statistic), float(pv)


def concordance(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(stats.spearmanr(y, p).statistic)


def skill_vs_persistence(y, p, y_prev):
    """RMSE skill score relative to a persistence forecast."""
    return 1.0 - rmse(y, p) / (rmse(y, y_prev) or 1e-12)
