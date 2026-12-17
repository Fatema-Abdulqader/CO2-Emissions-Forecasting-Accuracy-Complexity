"""Analysis helpers: error bands, banded confusion matrices, diagnostics, PI."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import metrics as M


# ---------------------------------------------------------------------------
def band_labels(n=5):
    return ["Low", "Lower-Mid", "Mid", "Upper-Mid", "High"][:n]


def quantile_bands(y, n=5):
    """Equal-frequency band index (0..n-1) for a target vector."""
    y = np.asarray(y, float)
    edges = np.quantile(y, np.linspace(0, 1, n + 1)[1:-1])
    return np.digitize(y, edges), edges


def banded_confusion(y_true, y_pred, n=5):
    """Regression concordance matrix in quantile-band space."""
    yt, _ = quantile_bands(y_true, n)
    edges = np.quantile(np.asarray(y_true, float), np.linspace(0, 1, n + 1)[1:-1])
    yp = np.digitize(np.asarray(y_pred, float), edges)
    lab = band_labels(n)
    cm = np.zeros((n, n), dtype=int)
    for a, b in zip(yt, yp):
        cm[a, b] += 1
    row_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    return pd.DataFrame(cm, index=pd.Series(lab, name="actual band"),
                        columns=pd.Series(lab, name="predicted band")), \
        pd.DataFrame(row_norm, index=lab, columns=lab)


def band_accuracy(cm_norm):
    d = np.diag(np.asarray(cm_norm, float))
    return float(d.mean()), d


def within_band_accuracy(y_true, y_pred, tol_frac=0.10):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    scale = np.maximum(np.abs(y_true), np.percentile(np.abs(y_true), 5))
    return float(np.mean(np.abs(y_pred - y_true) <= tol_frac * scale))


# ---------------------------------------------------------------------------
def conformal_intervals(y_tr, p_tr, y_te, p_te, alpha=0.10):
    """Inductive split conformal prediction intervals."""
    q = np.abs(np.asarray(y_tr, float) - np.asarray(p_tr, float))
    lvl = min(1.0, np.ceil((1 + len(q)) * (1 - alpha)) / len(q))
    z = stats.norm.ppf(lvl)
    half = np.quantile(q, min(0.999, lvl))
    return (np.asarray(p_te) - half, np.asarray(p_te) + half,
            float(np.mean((y_te >= p_te - half) & (y_te <= p_te + half))),
            float(half))


def pi_width(y_true, lo, hi):
    y = np.asarray(y_true, float)
    rng = np.percentile(y, 99) - np.percentile(y, 1)
    return float(np.mean(hi - lo) / (rng or 1.0))


# ---------------------------------------------------------------------------
def residual_diagnostics(y_true, y_pred):
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    r = y - p
    out = dict(
        resid_mean=float(r.mean()), resid_std=float(r.std()),
        resid_skew=float(stats.skew(r)), resid_kurtosis=float(stats.kurtosis(r)),
        durbin_watson=M.durbin_watson(y, p),
        shapiro_stat=M.shapiro(y, p)[0], shapiro_p=M.shapiro(y, p)[1],
        jb_stat=M.jarque_bera(y, p)[0], jb_p=M.jarque_bera(y, p)[1],
        bp_rho=M.breusch_pagan(y, p)[0], bp_p=M.breusch_pagan(y, p)[1],
        spearman_conc=M.concordance(y, p),
        rmse=M.rmse(y, p), r2=M.r2(y, p), mae=M.mae(y, p),
        n=int(len(r)))
    return out


def qq_points(y_true, y_pred, n=400):
    r = np.sort(np.asarray(y_true, float) - np.asarray(y_pred, float))
    q = stats.probplot(r, dist="norm")
    return q[0][0], q[0][1]        # theoretical quantiles, sample quantiles


def pp_points(y_true, y_pred, n=400):
    """Observed vs expected empirical cumulative probability of residuals."""
    r = np.sort(np.asarray(y_true, float) - np.asarray(y_pred, float))
    ecdf = (np.arange(1, len(r) + 1) - 0.5) / len(r)
    the = stats.norm.cdf((r - r.mean()) / (r.std() or 1.0))
    idx = np.linspace(0, len(r) - 1, min(n, len(r))).astype(int)
    return ecdf[idx], the[idx], r[idx]


# ---------------------------------------------------------------------------
def error_by_band(y_true, y_pred, n=5):
    yt, _ = quantile_bands(y_true, n)
    lab = band_labels(n)
    rows = []
    y = np.asarray(y_true, float)
    p = np.asarray(y_pred, float)
    for b in range(n):
        m = yt == b
        if m.sum() == 0:
            continue
        rows.append(dict(band=lab[b], n=int(m.sum()),
                         mean_actual=float(y[m].mean()),
                         mean_pred=float(p[m].mean()),
                         RMSE=M.rmse(y[m], p[m]), MAE=M.mae(y[m], p[m]),
                         bias=float(np.mean(p[m] - y[m])),
                         rel_bias_pct=float(100 * np.mean(p[m] - y[m]) /
                                            (np.mean(y[m]) or 1e-9))))
    return pd.DataFrame(rows)


def lead_lag_table(y, p, max_lag=6):
    rows = []
    for lg in range(-max_lag, max_lag + 1):
        rows.append(dict(lag=lg, corr=float(np.corrcoef(y[:-max(0, lg) or None],
                                                        np.roll(p, lg)[:len(y)
                                                        if lg <= 0 else
                                                        len(y) - lg]
                                                        )[0, 1])
                       if len(y) > abs(lg) + 10 else float("nan")))
    return pd.DataFrame(rows)
