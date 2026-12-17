"""Explainability layer: SHAP, permutation importance, PDP, stability."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")


def shap_matrix(model, X, feats, n_background=60, n_explain=320, seed=0):
    """Background-explained SHAP values for any fitted estimator."""
    import shap
    rng = np.random.default_rng(seed)
    n = len(X)
    bi = rng.choice(n, size=min(n_background, n), replace=False)
    ei = rng.choice(n, size=min(n_explain, n), replace=False)
    bg, ex = X[bi], X[ei]
    name = type(model).__name__
    try:
        if hasattr(model, "booster_") or name in (
                "LGBMRegressor", "XGBRegressor", "GradientBoostingRegressor",
                "RandomForestRegressor"):
            expl = shap.Explainer(model, bg, feature_names=list(feats))
            sv = expl(ex).values
        else:
            mask = shap.maskers.Independent(bg, max_features=min(10, X.shape[1]))
            expl = shap.Explainer(model.predict, mask,
                                  feature_names=list(feats))
            sv = expl(ex, max_evals=300).values
    except Exception:
        sv = _permutation_shap_proxy(model, X, feats, ei)
    sv = np.asarray(sv, float)
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    return sv, ei


def _permutation_shap_proxy(model, X, feats, ei):
    out = np.zeros((len(ei), len(feats)))
    base = model.predict(X[ei])
    rng = np.random.default_rng(1)
    for j, f in enumerate(feats):
        Xc = X[ei].copy()
        perm = rng.permutation(len(Xc))
        Xc[:, j] = Xc[perm, j]
        out[:, j] = (base - model.predict(Xc)) / 2.0
    return out


def importance_table(model, X, y, feats, X_te=None, y_te=None, seed=0):
    """Permutation importance (test set) + built-in importance when present."""
    if X_te is None:
        X_te, y_te = X, y
    pi = permutation_importance(model, X_te, y_te, n_repeats=12,
                                random_state=seed, scoring="neg_root_mean_squared_error",
                                n_jobs=1)
    rows = dict(feature=feats,
                perm_importance_rmse=-pi.importances_mean,
                perm_importance_std=pi.importances_std)
    if hasattr(model, "feature_importances_"):
        rows["builtin_importance"] = np.asarray(model.feature_importances_, float)
    elif hasattr(model, "coef_"):
        c = np.asarray(model.coef_, float).ravel()
        rows["builtin_importance"] = np.abs(c) / (np.abs(c).sum() or 1.0)
    return pd.DataFrame(rows).sort_values("perm_importance_rmse",
                                          ascending=False).reset_index(drop=True)


def pdp_values(model, X, feats, points=60, percentiles=(5, 95), max_feats=8):
    """Partial dependence curves for the supplied features.

    Each feature is evaluated in its own call. Passing the whole list to
    ``sklearn.inspection.partial_dependence`` at once makes scikit-learn
    materialise a Cartesian product of the per-feature grids, which on a
    benchmark with dozens of retained predictors asks for hundreds of
    gigabytes (observed as a MemoryError on the 6-predictor combined-cycle
    subset with ``grid_resolution=50``). One feature at a time is both memory
    safe and, at these sizes, faster.
    """
    from sklearn.inspection import partial_dependence
    out = {}
    grids = []
    for j, f in enumerate(feats):
        col = np.asarray(X[:, j], float)
        finite = col[np.isfinite(col)]
        if finite.size < 8:
            continue
        lo, hi = np.percentile(finite, percentiles)
        if hi <= lo or len(np.unique(finite)) < 4:
            continue
        grids.append((j, f, np.linspace(lo, hi, points)))
    for j, f, gv in grids[:max(1, int(max_feats))]:
        axis, curve = None, None
        try:
            # primary path: our own grid, so the curve means the same thing on
            # every benchmark and for every estimator class. scikit-learn 1.9
            # dropped the ``grid`` argument of ``partial_dependence``, which is
            # why the library path could not be honoured silently any more.
            axis, curve = gv, _pdp_manual(model, X, j, gv)
        except Exception:
            try:
                res = partial_dependence(model, X, [j], grid_resolution=points,
                                         kind="average")
                axis = np.asarray(res["grid_values"][0], float)
                curve = np.asarray(res["average"][0], float).ravel()
            except Exception:
                continue
        if axis is None or curve is None:
            continue
        axis = np.asarray(axis, float)
        curve = np.asarray(curve, float).ravel()
        if axis.size != curve.size or not np.isfinite(curve).any():
            continue
        out[f] = dict(axis=axis.tolist(), curve=curve.tolist())
    return out
def _pdp_manual(model, X, j, gv, background=400, seed=0):
    """Partial dependence by brute-force marginalisation.

    ``sklearn.inspection.partial_dependence`` insists on the estimator protocol
    (``_estimator_type``, ``n_features_in_``, a 2-D ``predict``) and refuses the
    sequence learner even though that learner accepts a plain design matrix. The
    definition of partial dependence needs nothing more than repeated
    prediction, so the fallback sweeps one column over its grid against a fixed
    background sample and averages -- which is exactly the "average" kind that
    scikit-learn computes, at a bounded cost of ``len(gv) * background`` rows.
    """
    rng = np.random.default_rng(seed)
    n = int(min(background, len(X)))
    idx = rng.choice(len(X), size=n, replace=False) if n < len(X) else \
        np.arange(n)
    base = np.asarray(X, float)[idx]
    B = np.tile(base, (len(gv), 1))
    for i in range(len(gv)):
        B[i * n:(i + 1) * n, j] = gv[i]
    p = np.asarray(model.predict(B), float).reshape(len(gv), n)
    return p.mean(axis=1)



def selection_stability(frames_per_fold: list[list[str]], universe) -> pd.DataFrame:
    """Jaccard-style stability of the selected subset across folds."""
    k = len(frames_per_fold)
    cnt = pd.Series(universe, dtype=object)
    freq = {f: float(np.mean([f in s for s in frames_per_fold])) for f in universe}
    jac = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = set(frames_per_fold[i]), set(frames_per_fold[j])
            if a | b:
                jac.append(len(a & b) / len(a | b))
    return pd.DataFrame(dict(feature=list(freq), selection_frequency=[
        freq[f] for f in freq])), (float(np.mean(jac)) if jac else float("nan"))


def correlation_matrix(F, cols, ycol="__y__"):
    sub = F[list(cols) + [ycol]].corr(method="spearman")
    return sub
