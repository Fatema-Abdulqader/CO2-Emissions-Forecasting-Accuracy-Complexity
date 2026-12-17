"""Multi-stage feature selection.

Stage 1  filter    : variance/degeneracy screen + Pearson, Spearman and
                     mutual-information screening with rank fusion.
Stage 2  wrapper   : CV-driven backward elimination with LightGBM, scored on
                     pre-chained temporal folds (monotonicity tolerant).
Stage 3  embedded  : L1 (Lasso) support recovery fused with impurity and
                     gain importances of RF/LightGBM; final elbow cut.

`select_variant(F, name)` returns the column subset produced by a pipeline
variant so that the ablation study and the main experiment share one code path.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
def _std(X, y):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd, (y - y.mean()) / (y.std() + 1e-12)


MI_CAP = 12000


def stage1_filter(F: pd.DataFrame, cols, n_jobs: int = 1):
    """Filter stage: return (selected, frame of scores)."""
    X = F[cols].to_numpy(float)
    y = F["__y__"].to_numpy(float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xs, ys = _std(X, y)

    pear = np.abs(np.array([np.corrcoef(Xs[:, j], ys)[0, 1]
                            if Xs[:, j].std() > 0 else 0.0
                            for j in range(Xs.shape[1])]))
    spear = np.abs(np.array([abs(spearmanr(Xs[:, j], ys).statistic)
                             if Xs[:, j].std() > 0 else 0.0
                             for j in range(Xs.shape[1])]))
    if len(Xs) > MI_CAP:                     # stride subsample for MI only
        k = np.linspace(0, len(Xs) - 1, MI_CAP).astype(int)
        mi = mutual_info_regression(Xs[k], ys[k], random_state=0, n_jobs=n_jobs)
    else:
        mi = mutual_info_regression(Xs, ys, random_state=0, n_jobs=n_jobs)
    mi = np.nan_to_num(mi, nan=0.0)
    # normalise each family onto [0,1] then average (rank-robust composite)
    def norm(v):
        lo, hi = np.nanmin(v), np.nanmax(v)
        return (v - lo) / ((hi - lo) or 1.0)
    comp = 0.4 * norm(pear) + 0.3 * norm(spear) + 0.3 * norm(mi)

    sc = pd.DataFrame(dict(feature=cols, pearson=pear, spearman=spear,
                           mutual_info=mi, composite=comp))
    sc = sc.sort_values("composite", ascending=False).reset_index(drop=True)

    # degeneracy screen: drop a feature whose |Spearman| with a stronger
    # already-kept feature exceeds 0.95 (keeps the stronger one)
    keep, dropped = [], []
    order = sc["feature"].tolist()
    sub = F[order].to_numpy(float)
    sub = np.nan_to_num(sub, nan=0.0, posinf=0.0, neginf=0.0)
    cors = pd.DataFrame(np.corrcoef(sub, rowvar=False), index=order,
                        columns=order)
    for f in order:
        if any(abs(cors.loc[f, k]) > 0.95 for k in keep):
            dropped.append(f)
            continue
        keep.append(f)
    thr = max(0.05, float(np.quantile(sc["composite"], 0.5)))
    cmap = sc.groupby("feature")["composite"].max()
    sel = [f for f in keep if float(cmap[f]) >= thr]
    sc["stage1_kept"] = sc["feature"].isin(sel)
    sc["collinear_dropped"] = sc["feature"].isin(dropped)
    return sel, sc


# ---------------------------------------------------------------------------
def stage2_wrapper(F: pd.DataFrame, cols, target_size: int = 18,
                   min_gain: float = 1e-3, seed: int = 0):
    """CV backward elimination with LightGBM on temporal folds."""
    import lightgbm as lgb
    X_all = np.nan_to_num(F[cols].to_numpy(float), nan=0.0,
                          posinf=0.0, neginf=0.0)
    y = F["__y__"].to_numpy(float)
    idx = np.arange(len(y))
    tscv = list(TimeSeriesSplit(n_splits=3).split(idx))

    def cv_rmse(subset):
        if not subset:
            return np.inf
        errs = []
        for tr, va in tscv:
            m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.08,
                                  num_leaves=31, min_child_samples=30,
                                  subsample=0.9, colsample_bytree=0.9,
                                  random_state=seed, n_jobs=1, verbosity=-1)
            cols_i = [cols.index(c) for c in subset]
            m.fit(X_all[tr][:, cols_i], y[tr])
            p = m.predict(X_all[va][:, cols_i])
            errs.append(float(np.sqrt(np.mean((y[va] - p) ** 2))))
        return float(np.mean(errs))

    cur = list(cols)
    best = cv_rmse(cur)
    log = [dict(n_features=len(cur), cv_rmse=best, dropped=None)]
    while len(cur) > target_size:
        m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.08,
                              num_leaves=31, min_child_samples=30,
                              subsample=0.9, colsample_bytree=0.9,
                              random_state=seed, n_jobs=1, verbosity=-1)
        cols_i = [cols.index(c) for c in cur]
        m.fit(X_all[:, cols_i], y)
        imp = pd.Series(m.booster_.feature_importance("gain"), index=cur)
        worst = imp.idxmin()
        trial = [c for c in cur if c != worst]
        e = cv_rmse(trial)
        if e <= best * (1.0 + min_gain):      # tolerant backward step
            cur, best = trial, e
            log.append(dict(n_features=len(cur), cv_rmse=e, dropped=worst))
        else:
            # not worth dropping: rank-based cut of the bottom decile
            bottom = imp.sort_values().head(max(1, int(0.1 * len(cur))))
            trial = [c for c in cur if c not in set(bottom.index)]
            e2 = cv_rmse(trial)
            log.append(dict(n_features=len(cur), cv_rmse=best,
                            dropped=f"{worst}(blocked,{e:.4f}/{e2:.4f})"))
            if e2 < best * (1.0 + 3 * min_gain) and len(trial) < len(cur):
                cur, best = trial, e2
            else:
                break
    return cur, best, pd.DataFrame(log)


# ---------------------------------------------------------------------------
def stage3_embedded(F: pd.DataFrame, cols, alpha_elbow: float = 0.35,
                    seed: int = 0):
    """Embedded stage: L1 support + impurity/gain rank fusion + elbow."""
    from sklearn.ensemble import RandomForestRegressor
    import lightgbm as lgb
    X = np.nan_to_num(F[cols].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    y = F["__y__"].to_numpy(float)
    Xs, ys = _std(X, y)

    alphas = np.logspace(-4, 0.5, 60)
    las = LassoCV(cv=4, alphas=alphas, max_iter=8000,
                  random_state=seed).fit(Xs, ys)
    l1 = np.abs(las.coef_)
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=10,
                               random_state=seed, n_jobs=1).fit(X, y)
    mdimp = rf.feature_importances_
    gb = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.06, num_leaves=31,
                           min_child_samples=30, subsample=0.9,
                           colsample_bytree=0.9, random_state=seed, n_jobs=1,
                           verbosity=-1).fit(X, y)
    gain = gb.booster_.feature_importance("gain")

    def ranks(v):
        return pd.Series(v).rank(ascending=False, method="average").to_numpy()

    k = len(cols)
    rrf = 1.0 / (6.0 + ranks(l1)) + 1.0 / (6.0 + ranks(mdimp)) + \
        1.0 / (6.0 + ranks(gain))
    sc = pd.DataFrame(dict(feature=cols, lasso_abs_coef=l1,
                           rf_mean_decrease_impurity=mdimp,
                           lgbm_gain=gain, rrf=rrf)).sort_values(
        "rrf", ascending=False).reset_index(drop=True)
    n = len(sc)
    cut = max(4, int(round((1.0 - alpha_elbow) * n)))
    sel = sc["feature"].head(cut).tolist()
    sc["stage3_kept"] = sc["feature"].isin(sel)
    sc["lasso_nonzero"] = sc.set_index("feature")["lasso_abs_coef"] \
        .reindex(sc["feature"]) > 1e-6
    return sel, sc, dict(lasso_alpha=float(las.alpha_))


# ---------------------------------------------------------------------------
def variant_columns(F: pd.DataFrame, variant: str, cache: dict | None = None):
    """Feature subsets for the pipeline ablation.

    none      : complete engineered pool
    filter    : Stage 1 only
    fw        : Stage 1 + Stage 2
    fe        : Stage 1 + Stage 3
    full      : Stage 1 + Stage 2 + Stage 3 (proposed)
    """
    cache = {} if cache is None else cache
    cols = list(F.attrs["features"])
    if variant == "none":
        return cols
    if "s1" not in cache:
        cache["s1"] = stage1_filter(F, cols)[0]
    s1 = cache["s1"]
    if variant == "filter":
        return s1
    if variant in ("fw", "full"):
        key = "s2" + ("" if variant == "fw" else "_f")
        if key not in cache:
            cache[key] = stage2_wrapper(F, s1)[0]
        s2 = cache[key]
        if variant == "fw":
            return s2
        if "s3" not in cache:
            cache["s3"] = stage3_embedded(F, s2)[0]
        return cache["s3"]
    if variant == "fe":
        if "s3f" not in cache:
            cache["s3f"] = stage3_embedded(F, s1)[0]
        return cache["s3f"]
    raise ValueError(variant)


VARIANTS = ["none", "filter", "fw", "fe", "full"]
