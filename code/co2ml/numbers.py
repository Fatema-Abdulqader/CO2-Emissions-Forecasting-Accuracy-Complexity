"""Emit manuscript/numbers.tex.

Every inline number in the prose is a LaTeX macro generated here from the
stored artefacts, so text and results cannot drift apart.  Missing artefacts
degrade to ``--`` rather than raising, which lets the paper compile at any
stage of the experiment.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

PREFIX = {"D1_CCPP": "dOne", "D2_GT": "dTwo", "D3_IND": "dThree",
          "D4_PLANT": "dFour"}
MODEL_NAME = {"ridge": "ridge regression", "svr": "SVR",
              "rf": "random forest", "gbr": "gradient boosting",
              "xgboost": "XGBoost", "lightgbm": "LightGBM",
              "mlp": "multilayer perceptron", "cnn_lstm": "CNN-LSTM",
              "persistence": "persistence", "mean": "the historical mean",
              "sarima": "SARIMA", "seasonal_persistence":
                  "seasonal persistence",
              "ols_instruments": "OLS on the raw instruments"}
STAGE_MACROS = {
    "stats": "Stats", "selection": "Select", "sota": "Sota",
    "references": "Refs", "ablation_pipeline": "Ablpipe",
    "ablation_hp": "Ablhp", "diagnostics": "Diag", "xai": "Xai",
    "total": "Total"}


def _fmt(v, nd=3):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "--"
    if not np.isfinite(f):
        return "--"
    return f"{f:.{nd}f}"


_DIGITS = str.maketrans("0123456789", "ZZZZZZZZZZ")
_WORDS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
          "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def _san(key):
    """LaTeX control sequences may not contain digits.

    A single stray digit in a macro name aborts the whole document with
    ``Missing \\begin{document}`` (observed with one such name), which is a
    needlessly expensive way to lose a build, so digit-bearing names are
    transliterated here rather than trusted to the caller.
    """
    out = key
    for d, w in _WORDS.items():
        out = out.replace(d, w)
    return out


class Bag:
    """Macro bag with a default value, so no reference is ever undefined."""

    def __init__(self):
        self.v = {}

    def set(self, key, val):
        self.v[_san(key)] = str(val)

    def default(self, key):
        self.v.setdefault(_san(key), "--")

    def emit(self):
        keys = sorted(self.v)
        return [f"\\newcommand{{\\{k}}}{{{self.v[k]}}}" for k in keys]


def _read_csv(res, base, sub=""):
    path = os.path.join(res, base + sub + ".csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def _read_json(res, name):
    path = os.path.join(res, name + ".json")
    return json.load(open(path)) if os.path.exists(path) else None


def _group(fn, bag, *a):
    """Populate one macro group; failures leave that group as ``--``."""
    try:
        fn(bag, *a)
    except Exception as exc:            # partial runs must still compile
        print(f"[numbers] group {fn.__name__} incomplete: "
              f"{type(exc).__name__}: {exc}", flush=True)


def _g_profile(bag, k, p, res, st):
    r = st[st.dataset == k].iloc[0]
    bag.set(p + "Rows", f"{int(r['rows']):,}")
    bag.set(p + "Pool", int(r["pool"]))
    bag.set(p + "Mean", _fmt(r["target_mean"], 4))
    bag.set(p + "Std", _fmt(r["target_std"], 4))
    bag.set(p + "Min", _fmt(r["target_min"], 4))
    bag.set(p + "Max", _fmt(r["target_max"], 4))
    bag.set(p + "SkewT", _fmt(r.get("target_skew"), 2))
    bag.set(p + "Units", str(r["units"]).replace("CO2", "CO$_2$"))


def _g_selection(bag, k, p, res, st):
    s = _read_json(res, "sel_summary_" + k) or {}
    pool = max(int(s.get("pool", 0) or 0), 1)
    for i in (1, 2, 3):
        bag.set(p + "S" + "ABC"[i - 1], s.get(f"stage{i}", "--"))
    bag.set(p + "Red", _fmt(100 * (1 - s.get("stage3", 0) / pool), 1))
    st = _read_json(res, "stability_" + k) or {}
    bag.set(p + "Jac", _fmt(st.get("jaccard"), 3))
    sel = s.get("selected") or []
    bag.set(p + "FeatList", ", ".join(
        "\\texttt{" + x.replace("_", "\\_") + "}" for x in sel[:6]))
    bag.set(p + "NRet", len(sel))


    # what the wrapper actually removed, and which model the attribution layer
    # explains: both are properties of the executed protocol that the prose has
    # to state rather than assume
    _s1 = int(s.get("stage1", 0) or 0)
    _s2 = int(s.get("stage2", 0) or 0)
    bag.set(p + "SDrops", str(max(0, _s1 - _s2)))
    ex = _read_json(res, "explained_" + k) or {}
    if ex.get("explained_model"):
        bag.set(p + "ExplainedModel",
                MODEL_NAME.get(str(ex["explained_model"]),
                               str(ex["explained_model"])))
        bag.set(p + "ExplainedRel",
                "the winning model itself" if ex.get("same_model")
                else "the strongest tree-ensemble learner, not the winner")
    # how far the attributed learner sits behind the winner, measured on the
    # same hold-out records and with the same paired test the results section
    # uses elsewhere: this is what licenses explaining a runner-up
    _sg = _read_csv(res, "significance", "_" + k)
    _em = str(ex.get("explained_model", ""))
    if _sg is not None and _em and "model" in _sg.columns:
        _row = _sg[_sg.model.astype(str) == _em]
        if len(_row):
            _r0 = _row.iloc[0]
            bag.set(p + "ExplainedGap", _fmt(_r0.get("delta_rmse_pct"), 2))
            bag.set(p + "ExplainedGapP", _fmt(_r0.get("p_paired_t"), 3))
            bag.set(p + "ExplainedN", str(int(_r0.get("n", 0) or 0)))

def _g_sota(bag, k, p, res, st):
    so = _read_csv(res, "sota", "_" + k)
    rf = _read_csv(res, "references", "_" + k)
    if so is None or not len(so):
        return
    both = pd.concat([x for x in (so, rf) if x is not None and len(x)],
                     ignore_index=True)
    b = both.sort_values("rmse").iloc[0]
    srow = st[st.dataset == k].iloc[0] if len(st) else None
    sd = float(srow["target_std"]) if srow is not None else 1.0
    bag.set(p + "BestModel", str(b["model"]))
    bag.set(p + "BestName", MODEL_NAME.get(b["model"], str(b["model"])))
    bag.set(p + "Rmse", _fmt(b["rmse"]))
    bag.set(p + "Mae", _fmt(b["mae"]))
    bag.set(p + "Rtwo", _fmt(b["r2"]))
    bag.set(p + "NormRmse", _fmt(b["rmse"] / sd if sd else np.nan))
    bag.set(p + "Mape", _fmt(b["mape"], 2))
    bag.set(p + "Smape", _fmt(b["smape"], 2))
    bag.set(p + "Medae", _fmt(b["medae"]))
    bag.set(p + "CVstd", _fmt(b.get("rmse_cv_std")))
    bag.set(p + "NFeat", int(b["n_features"]))
    bag.set(p + "PredMs", _fmt(b.get("predict_per_row_ms"), 3))
    bag.set(p + "RefitS", _fmt(b.get("ho_train_s"), 2))
    refs = both[both.model.isin(list(MODEL_NAME)[8:])]
    if len(refs):
        w = refs.sort_values("rmse").iloc[0]
        bag.set(p + "RefName", MODEL_NAME.get(w["model"], str(w["model"])))
        bag.set(p + "RefRmse", _fmt(w["rmse"]))
        bag.set(p + "RefRtwo", _fmt(w["r2"]))
        bag.set(p + "Skill", _fmt(100 * (1 - b["rmse"] / w["rmse"]), 1))
    # --- family-level comparison macros (used by the discussion prose) ---
    FAM = {"ridge": "lin", "svr": "ker", "rf": "tree", "gbr": "tree",
           "xgboost": "tree", "lightgbm": "tree", "cnn_lstm": "nn",
           "mlp": "nn"}
    so2 = so.copy()
    so2["fam"] = so2["model"].map(FAM.get)
    fam = so2.dropna(subset=["fam"]).groupby("fam")["rmse"].min()
    others = [v for f_, v in fam.items() if f_ in ("lin", "ker")]
    if "tree" in fam and others:
        bag.set(p + "TreeBeatPct",
                _fmt(100.0 * (1.0 - fam["tree"] / min(others)), 1))
    if "tree" in fam and "nn" in fam:
        bag.set(p + "NeuralVsTreePct",
                _fmt(100.0 * (1.0 - fam["nn"] / fam["tree"]), 1))
    if "tree" in fam and "lin" in fam:
        bag.set(p + "LinearVsTreePct",
                _fmt(100.0 * (1.0 - fam["lin"] / fam["tree"]), 1))
    if rf is not None and len(rf):
        sa = rf[rf["model"].astype(str).str.contains("sarima", case=False)]
        sa = sa[np.isfinite(sa["rmse"])]
        if len(sa):
            best_ml = so["rmse"].min()
            bag.set(p + "SarimaGap",
                    _fmt(100.0 * (float(sa["rmse"].iloc[0]) / best_ml - 1.0), 1))

    w2 = so[so.model != b["model"]].sort_values("rmse")
    if len(w2):
        bag.set(p + "SecondModel",
                MODEL_NAME.get(w2.iloc[0]["model"], str(w2.iloc[0]["model"])))
        bag.set(p + "SecondRmse", _fmt(w2.iloc[0]["rmse"]))
    sp = so.sort_values("rmse")
    if len(sp) > 1:
        bag.set(p + "Gap", _fmt(sp.iloc[1]["rmse"] - sp.iloc[0]["rmse"]))


def _g_diagnostics(bag, k, p, res, st):
    dg = _read_csv(res, "diagnostics", "_" + k)
    if dg is None or not len(dg):
        return
    d = dg.sort_values("rmse").iloc[0]
    def _g(col, default=np.nan):
        v = d.get(col, default)
        try:
            v = float(v)
        except Exception:
            return default
        return v if np.isfinite(v) else default
    for col, suf, nd in [("durbin_watson", "DW", 2), ("resid_skew", "Skew", 2),
                         ("bp_rho", "BpRho", 2),
                         ("shapiro_stat", "ShapiroW", 3),
                         ("resid_kurtosis", "Kurt", 2),
                         ("resid_mean", "Bias", 4),
                         ("jb_stat", "JB", 1),
                         ("rmse", "DiagRmse", 3)]:
        bag.set(p + suf, _fmt(_g(col), nd))
    cov = _g("pi_coverage")
    bag.set(p + "Cov", _fmt(100.0 * cov, 1) if np.isfinite(cov) else "--")
    bag.set(p + "CovDev", _fmt(abs(100.0 * cov - 90.0), 1)
            if np.isfinite(cov) else "--")
    bag.set(p + "RelPI", _fmt(_g("pi_relative"), 3))
    bag.set(p + "SWp", _fmt(_g("shapiro_p"), 4))
    bag.set(p + "JBp", _fmt(_g("jb_p"), 4))
    # non-negativity violations, best model and whole portfolio
    _pp = os.path.join(res, f"preds_{k}.json")
    if os.path.exists(_pp):
        _pr = json.load(open(_pp))
        _best = str(d.get("model", ""))
        _shares = {}
        for _m, _v in _pr.items():
            _a = np.asarray(_v.get("pred", []), float)
            if _a.size:
                _shares[str(_m)] = 100.0 * float((_a < 0).mean())
        if _shares:
            bag.set(p + "NegPred", _fmt(_shares.get(_best, 0.0), 1))
            bag.set(p + "NegPredMax", _fmt(max(_shares.values()), 1))
            bag.set(p + "NegPredN", str(int(sum(1 for v in _shares.values()
                                                if v > 0))))
            _pm = {}
            for _m, _v in _pr.items():
                _a = np.asarray(_v.get("pred", []), float)
                if _a.size and (_a < 0).any():
                    _pm[_m] = float(_a.min())
            bag.set(p + "NegPredMin", _fmt(min(_pm.values()) if _pm else 0.0,
                                           3))


def _g_ablation(bag, k, p, res, st):
    ab = _read_csv(res, "ablation_pipeline", "_" + k)
    if ab is not None and len(ab):
        # variants are written by stage_ablation_pipeline as V0=none,
        # V1=filter, V2=fw (filter+wrapper), V3=fe (filter+embedded),
        # V4=full (all three stages); the best learner per variant is quoted
        VAR = [("none", "None"), ("filter", "Filt"), ("fw", "Wrap"),
               ("fe", "Embed"), ("full", "Full")]
        base = ab[ab.variant == "none"]
        r0 = base["rmse"].min() if len(base) else np.nan
        n0 = (int(base.loc[base["rmse"].idxmin(), "n_features"])
              if len(base) else np.nan)
        for v, tag in VAR:
            sub = ab[ab.variant == v]
            if not len(sub):
                continue
            row = sub.loc[sub["rmse"].idxmin()]
            bag.set(p + "Abl" + tag, _fmt(sub["rmse"].min()))
            bag.set(p + "Abl" + tag + "Rtwo", _fmt(row["r2"]))
            bag.set(p + "Abl" + tag + "N", int(row["n_features"]))
            # cost of the variant relative to the unselected pool, in %
            if np.isfinite(r0) and r0 > 0:
                bag.set(p + "AblCost" + tag,
                        _fmt(100.0 * (sub["rmse"].min() / r0 - 1.0), 1))
            if np.isfinite(n0) and n0 > 0:
                bag.set(p + "AblKeep" + tag,
                        _fmt(100.0 * int(row["n_features"]) / n0, 0))
    hp = _read_csv(res, "ablation_hp", "_" + k)
    if hp is not None and len(hp):
        g = hp.groupby("level")["rmse"].mean()
        bag.set(p + "HpLo", _fmt(g.iloc[0]))
        bag.set(p + "HpHi", _fmt(g.iloc[-1]))
        bag.set(p + "HpGain", _fmt(100 * (1 - g.iloc[-1] / g.iloc[0]), 1))
        bag.set(p + "HpCfgs", int(hp["n_iter"].sum()))
        bag.set(p + "HpTime", _fmt(hp["tune_s"].sum(), 0))
        bestlvl = hp.groupby("level")["rmse"].mean().idxmin()
        bag.set(p + "HpBest", int(bestlvl))


def _g_significance(bag, k, p, res, st):
    """Macros for the record-level paired tests (Section V inference)."""
    sg = _read_csv(res, "significance", "_" + k)
    if sg is None or not len(sg) or "p_paired_t" not in sg.columns:
        return

    def pstr(x):
        try:
            x = float(x)
        except Exception:
            return "--"
        if not np.isfinite(x):
            return "--"
        if x < 1e-3:
            return "$<10^{-3}$"
        return f"{x:.3f}"

    for col, tag in [("svr", "Svr"), ("ridge", "Ridge"),
                     ("lightgbm", "Lgbm"), ("rf", "Rf"),
                     ("xgboost", "Xgb"), ("gbr", "Gbr"),
                     ("cnn_lstm", "Lstm"), ("mlp", "Mlp")]:
        sub = sg[sg["model"] == col]
        if not len(sub):
            continue
        r = sub.iloc[0]
        bag.set(p + "PvsBest" + tag, pstr(r["p_paired_t"]))
        bag.set(p + "DvsBest" + tag, _fmt(r["delta_rmse_pct"], 1))
        bag.set(p + "SignAgr" + tag, _fmt(100.0 * r["sign_agreement"], 1))
    n_sig = int(np.nansum(sg["significant"].astype(float)))
    bag.set(p + "SigCount", f"{n_sig}/{len(sg)}")
    bag.set(p + "RefBest", str(sg["reference"].iloc[0]))
    meta = _read_json(res, "significance_meta_" + k) or {}
    if meta.get("n_records"):
        bag.set(p + "NRec", f"{int(meta['n_records']):,}")
    if meta.get("nfolds"):
        bag.set(p + "FoldFloor", _fmt(meta["fold_wilcoxon_floor"], 3))


def _g_xai(bag, k, p, res, st):
    sh = _read_csv(res, "shap_summary", "_" + k)
    if sh is not None and len(sh):
        tot = float(sh["mean_abs_shap"].sum()) or 1.0
        bag.set(p + "ShapTop", "\\texttt{"
            + str(sh["feature"].iloc[0]).replace("_", "\\_") + "}")
        bag.set(p + "ShapTopPct",
                _fmt(100 * float(sh["mean_abs_shap"].iloc[0]) / tot, 1))
        bag.set(p + "ShapTopB", "\\texttt{"
            + str(sh["feature"].iloc[1]).replace("_", "\\_") + "}"
            if len(sh) > 1 else "--")
        bag.set(p + "ShapTopBPct",
                _fmt(100 * float(sh["mean_abs_shap"].iloc[1]) / tot, 1)
                if len(sh) > 1 else "--")
    # direction of the partial-dependence curve behind each headline
    # attribution: "monotone" is a claim the artefacts have to support, so it is
    # measured (Spearman between the swept predictor and the predicted level)
    pdp = _read_json(res, "pdp_" + k) or {}
    if sh is not None and len(sh) and pdp:
        def _rho(feat):
            e = pdp.get(str(feat))
            if not e:
                return float("nan")
            a = np.asarray(e.get("axis", []), float)
            c = np.asarray(e.get("curve", []), float)
            if a.size < 3 or a.size != c.size:
                return float("nan")
            ra = pd.Series(a).rank().to_numpy()
            rc = pd.Series(c).rank().to_numpy()
            sd = float(((ra - rc) ** 2).sum())
            return 1.0 - 6.0 * sd / (a.size * (a.size ** 2 - 1))
        _r1 = _rho(sh["feature"].iloc[0])
        _r2 = _rho(sh["feature"].iloc[1]) if len(sh) > 1 else float("nan")
        bag.set(p + "PdpRho", _fmt(_r1, 2))
        if len(sh) > 1:
            bag.set(p + "PdpRhoB", _fmt(_r2, 2))
        # the adjective the prose may use, chosen by the weaker of the two
        # measured curves rather than by an impression of the plot
        _vals = [abs(x) for x in (_r1, _r2) if np.isfinite(x)]
        bag.set(p + "PdpWord", "not" if not _vals else
                ("monotonically" if min(_vals) >= 0.97 else
                 "near-monotonically" if min(_vals) >= 0.85 else
                 "broadly"))
    # stage_xai writes importance_<key>.csv; reading the other name silently
    # produced an undefined "--" macro for every benchmark
    # third-ranked attribution, so the prose never has to name a feature by
    # hand, plus the rank and mass of the one emission-instrument channel that
    # survives selection -- the claim "the model is not reading back an
    # instrument" has to be checkable in the text
    if sh is not None and len(sh) > 2:
        bag.set(p + "ShapTopC", "\\texttt{"
            + str(sh["feature"].iloc[2]).replace("_", "\\_") + "}")
        bag.set(p + "ShapTopCPct",
                _fmt(100 * float(sh["mean_abs_shap"].iloc[2]) / tot, 1))
    if sh is not None and len(sh):
        _cols = [str(c) for c in sh["feature"]]
        _tgt = next((c for c in _cols if c.startswith("co_mg")), None)
        if _tgt:
            bag.set(p + "CoRank", str(_cols.index(_tgt) + 1))
            bag.set(p + "CoShare",
                    _fmt(100.0 * float(sh.loc[sh["feature"] == _tgt,
                                              "mean_abs_shap"].iloc[0]) / tot,
                         1))
            bag.set(p + "CoName",
                    "\\texttt{" + _tgt.replace("_", "\\_") + "}")
    pi = _read_csv(res, "importance", "_" + k)
    if pi is not None and len(pi):
        bag.set(p + "PermTop", "\\texttt{"
            + str(pi.iloc[0].get("feature", "--")).replace("_", "\\_") + "}")
        bag.set(p + "PermTopPct", _fmt(
            100.0 * float(pi.iloc[0].get("perm_importance_rmse", 0.0))
            / (float(pi["perm_importance_rmse"].sum()) or 1.0), 1))
        # honest statistics of the cross-check itself: how large the biggest
        # perturbation penalty is, how many predictors are positive beyond
        # noise, and how much the ranking overlaps the SHAP attribution
        _v = np.asarray(pi["perm_importance_rmse"], float)
        _sd = np.asarray(pi.get("perm_importance_std", np.zeros_like(_v)),
                         float)
        _sd = np.where(np.isfinite(_sd), _sd, 0.0)
        bag.set(p + "PermMax", _fmt(float(np.nanmax(_v)), 4))
        bag.set(p + "PermPos", str(int((_v > 2.0 * _sd).sum())))
        bag.set(p + "PermN", str(int(len(_v))))
        if sh is not None and len(sh):
            _a = set(str(x) for x in pi.sort_values(
                "perm_importance_rmse", ascending=False)["feature"].head(3))
            _b = set(str(x) for x in sh["feature"].head(3))
            bag.set(p + "PermOverlap", str(len(_a & _b)))


def _g_hp(bag, k, p, res, st):
    """Per-learner hyper-parameter ladder statistics.

    ``?HpLo``/``?HpHi``/``?HpGain`` (set by _g_ablation) compare the *mean*
    RMSE over learners at H0 and H3. That average is non-monotone in the
    budget, so the macros here additionally summarise the per-learner
    improvement, its range, and how many intermediate levels are actively
    worse than shipping defaults -- a result worth stating rather than hiding.
    """
    hp = _read_csv(res, "ablation_hp", "_" + k)
    if hp is None or not len(hp) or "level" not in hp.columns:
        return
    piv = hp.pivot_table(index="model", columns="level", values="rmse",
                         aggfunc="min")
    lv = [c for c in sorted(piv.columns)]
    if len(lv) < 2:
        return
    gains = []
    for m in piv.index:
        a = piv.loc[m, lv[0]]
        b = piv.loc[m, lv[-1]]
        if np.isfinite(a) and np.isfinite(b) and a > 0:
            gains.append(100.0 * (1.0 - b / a))
    if gains:
        bag.set(p + "HpGainModelMean", _fmt(float(np.mean(gains)), 1))
        bag.set(p + "HpGainModelMin", _fmt(float(np.min(gains)), 1))
        bag.set(p + "HpGainModelMax", _fmt(float(np.max(gains)), 1))
    means = piv.mean(axis=0)
    n_worse = int(sum(1 for c in lv[:-1] if means[c] > means[lv[0]]))
    bag.set(p + "HpHarmful", n_worse)
    bag.set(p + "HpHarmfulPct", _fmt(100.0 * n_worse / max(1, len(lv) - 1), 0))
    bag.set(p + "HpLevelFirst", _fmt(float(means[lv[0]])))
    bag.set(p + "HpLevelWorst", _fmt(float(means.max())))
    bag.set(p + "HpLevelLast", _fmt(float(means[lv[-1]])))
    ts = hp.groupby("level")["tune_s"].sum()
    bag.set(p + "HpTimeFirst", _fmt(float(ts.get(lv[0], 0.0)), 1))
    bag.set(p + "HpTimeFull", _fmt(float(ts.get(lv[-1], 0.0)), 1))
    bag.set(p + "HpTimeAll", _fmt(float(ts.sum()), 1))
    ncfg = hp.groupby("level")["n_iter"].sum()
    bag.set(p + "HpCfgFull", int(ncfg.get(lv[-1], 0)))
    bag.set(p + "HpCfgAll", int(ncfg.sum()))


def _g_samples(bag, k, p, res, st):
    sm = _read_csv(res, "samples", "_" + k)
    if sm is None or not len(sm):
        return
    rel = pd.to_numeric(sm.get("rel_err_pct", sm.get("rel_error_pct")),
                         errors="coerce")
    rel = rel if isinstance(rel, pd.Series) else pd.Series(dtype=float)
    ok = pd.to_numeric(sm.get("band_correct", sm.get("pred_band")),
                       errors="coerce")
    ok = ok if isinstance(ok, pd.Series) else pd.Series(dtype=float)
    if "band_correct" not in sm.columns and "pred_band" in sm.columns:
        ok = (sm["pred_band"] == sm.get("band")).astype(float)
    bag.set(p + "SampMaxErr", _fmt(rel.max(), 1))
    bag.set(p + "SampMedErr", _fmt(rel.median(), 1))
    if ok.notna().any():
        bag.set(p + "SampAcc", _fmt(100 * ok.mean(), 0))


def _g_runtime(bag, k, p, res, st):
    so = _read_csv(res, "sota", "_" + k)
    if so is None or not len(so):
        return
    bag.set(p + "TrainFast", _fmt(so["train_s"].min(), 2))
    bag.set(p + "TrainSlow", _fmt(so["train_s"].max(), 1))
    bag.set(p + "Ratio", _fmt(so["train_s"].max()
                              / max(so["train_s"].min(), 1e-6), 0))


def build(root, keys=None):
    keys = keys or list(PREFIX)
    res = os.path.join(root, "results")
    bag = Bag()
    st = _read_csv(res, "dataset_stats")
    if st is not None and "dataset" in st:
        st = st[st.dataset.isin(keys)]
    else:
        st = pd.DataFrame(columns=["dataset", "rows", "pool", "target_std"])
    if len(st):
        bag.set("totRows", f"{int(st['rows'].sum()):,}")
        bag.set("totPool", int(st["pool"].sum()))
    else:
        bag.set("totRows", "--")
        bag.set("totPool", "--")
    bag.set("nDatasets", len(keys))

    for k in keys:
        if k not in PREFIX:
            continue
        p = PREFIX[k]
        for fn in (_g_profile, _g_selection, _g_sota, _g_diagnostics,
                   _g_ablation, _g_significance, _g_hp, _g_xai, _g_samples,
                   _g_runtime):
            _group(fn, bag, k, p, res, st)

    # cross-dataset aggregates
    mode = {}
    if len(st) and "mode" in st.columns:
        for _, r in st.iterrows():
            mode[str(r["dataset"])] = str(r.get("mode", ""))
    rows = []
    for k in keys:
        nm = PREFIX[k] + "Rmse"
        if nm in bag.v and bag.v[nm] != "--":
            rows.append((float(bag.v[nm]), float(bag.v[PREFIX[k] + "Rtwo"]),
                         float(bag.v[PREFIX[k] + "Skill"])
                         if bag.v.get(PREFIX[k] + "Skill", "--") != "--"
                         else np.nan))
    if rows:
        bag.set("meanRmse", _fmt(np.mean([r[0] for r in rows])))
        bag.set("meanRtwo", _fmt(np.mean([r[1] for r in rows])))
        bag.set("bestRmseMin", _fmt(np.min([r[0] for r in rows])))
        bag.set("bestRmseMax", _fmt(np.max([r[0] for r in rows])))
        bag.set("bestRtwoMin", _fmt(np.min([r[1] for r in rows])))
        bag.set("bestRtwoMax", _fmt(np.max([r[1] for r in rows])))
        sk = [r[2] for r in rows if np.isfinite(r[2])]
        bag.set("meanSkill", _fmt(np.mean(sk), 1) if sk else "--")
        # skill over the h>=1 benchmarks only (nowcasting is not forecasting)
        keys_by_pos = [k for k in keys if k in PREFIX
                       and PREFIX[k] + "Rmse" in bag.v
                       and bag.v[PREFIX[k] + "Rmse"] != "--"]
        skf = [float(bag.v[PREFIX[k] + "Skill"]) for k in keys_by_pos
               if mode.get(k, "") != "nowcast"
               and bag.v.get(PREFIX[k] + "Skill", "--") != "--"]
        bag.set("meanSkillFc", _fmt(np.mean(skf), 1) if skf else "--")
        skn = [float(bag.v[PREFIX[k] + "Skill"]) for k in keys_by_pos
               if mode.get(k, "") == "nowcast"
               and bag.v.get(PREFIX[k] + "Skill", "--") != "--"]
        bag.set("meanSkillNow", _fmt(np.mean(skn), 1) if skn else "--")

    # conformal-coverage aggregates: nominal level is 90%
    cov = []
    for kk in keys:
        v = bag.v.get(PREFIX[kk] + "Cov", "--")
        try:
            f = float(str(v).replace(",", ""))
        except Exception:
            continue
        if np.isfinite(f):
            cov.append(f)
    if cov:
        bag.set("minCov", _fmt(float(np.min(cov)), 1))
        bag.set("maxCov", _fmt(float(np.max(cov)), 1))
        bag.set("maxCovDev", _fmt(float(np.max(np.abs(np.array(cov) - 90.0))),
                                 1))

    # cross-benchmark hyper-parameter ladder aggregates
    def _vals(suffix):
        out = []
        for kk in keys:
            v = bag.v.get(PREFIX[kk] + suffix, "--")
            try:
                f = float(str(v).replace(",", ""))
            except Exception:
                continue
            if np.isfinite(f):
                out.append(f)
        return out
    g = _vals("HpGainModelMean")
    if g:
        bag.set("meanHpGain", _fmt(float(np.mean(g)), 1))
    gmax = _vals("HpGainModelMax")
    if gmax:
        bag.set("maxHpGain", _fmt(float(np.max(gmax)), 1))
    gtot = _vals("HpTimeAll")
    if gtot:
        bag.set("hpSearchS", _fmt(float(np.sum(gtot)), 0))
    cfg = _vals("HpCfgAll")
    if cfg:
        bag.set("hpCfgTotal", int(np.sum(cfg)))

    # timings
    tm = {}
    for f in os.listdir(res) if os.path.isdir(res) else []:
        if f.startswith("timing_") and f.endswith(".json"):
            d = json.load(open(os.path.join(res, f)))
            tm[d["dataset"]] = d["stages"]
    if tm:
        def tot(stage):
            return sum(float(v.get(stage, 0) or 0) for v in tm.values())
        bag.set("totalWall", _fmt(tot("total") / 60, 1))
        bag.set("selWall", _fmt(tot("selection"), 0))
        bag.set("sotaWall", _fmt(tot("sota") / 60, 1))
        bag.set("xaiWall", _fmt(tot("xai") / 60, 1))
        bag.set("hpWall", _fmt(tot("ablation_hp") / 60, 1))
        bag.set("ablWall", _fmt(tot("ablation_pipeline") / 60, 1))
        bag.set("refWall", _fmt(tot("references") / 60, 1))
        bag.set("diagWall", _fmt(tot("diagnostics") / 60, 1))
    for k in keys:
        if k in tm:
            for stage, nm in STAGE_MACROS.items():
                bag.set(PREFIX[k] + "T" + nm, _fmt(tm[k].get(stage), 1))

    # ensure every macro used in the prose exists
    need = ["totRows", "totPool", "nDatasets", "meanRmse", "meanRtwo",
            "meanSkillFc", "meanSkillNow", "meanHpGain", "maxHpGain",
            "hpSearchS", "hpCfgTotal",
            "meanSkill", "bestRmseMin", "bestRmseMax", "bestRtwoMin",
            "bestRtwoMax", "totalWall", "selWall", "sotaWall", "xaiWall",
            "hpWall", "ablWall", "refWall", "diagWall"]
    for k in keys:
        p = PREFIX[k]
        need += [p + s for s in [
            "Rows", "Pool", "Mean", "Std", "Min", "Max", "SkewT", "Units",
            "SA", "SB", "SC", "Red", "Jac", "FeatList", "NRet", "BestModel",
            "BestName", "Rmse", "Mae", "Rtwo", "NormRmse", "Mape", "Smape",
            "Medae", "CVstd", "NFeat", "PredMs", "RefitS", "RefName",
            "RefRmse", "RefRtwo", "Skill", "SecondModel", "SecondRmse", "Gap",
            "TreeBeatPct", "NeuralVsTreePct", "LinearVsTreePct", "SarimaGap",
            "PvsBestSvr", "PvsBestRidge", "DvsBestSvr", "DvsBestRidge",
            "SigCount", "NRec", "FoldFloor", "RefBest",
            "PvsBestRf", "PvsBestLgbm", "DvsBestLgbm", "DvsBestRf",
            "PvsBestXgb", "DvsBestXgb", "PvsBestGbr", "DvsBestGbr",
            "PvsBestLstm", "DvsBestLstm", "SignAgrSvr",
            "AblCostFull", "AblCostWrap", "AblKeepFull", "AblKeepWrap",
            "AblEmbed", "AblEmbedN",
            "HpGainModelMean", "HpGainModelMin", "HpGainModelMax",
            "HpHarmful", "HpLevelFirst", "HpLevelWorst", "HpLevelLast",
            "HpTimeFull", "HpTimeAll", "HpCfgFull", "HpCfgAll",
            "DW", "Skew", "BpRho", "ShapiroW", "Kurt", "Bias", "DiagRmse",
            "Cov", "SWp", "HpLo", "HpHi", "HpGain", "HpCfgs", "HpTime",
            "HpBest", "ShapTop", "ShapTopPct", "ShapTopB", "ShapTopBPct",
            "PermTop", "SampMaxErr", "SampMedErr", "SampAcc", "TrainFast",
            "TrainSlow", "Ratio", "AblNone", "AblFull", "AblFilt", "AblWrap",
            "AblNoneRtwo", "AblFullRtwo", "AblFiltRtwo", "AblWrapRtwo", "AblNoneN",
            "AblFullN", "AblFiltN", "AblWrapN"]]
        need += [p + "T" + nm for nm in STAGE_MACROS.values()]
    for n in need:
        bag.default(n)

    txt = "\n".join(["% AUTO-GENERATED from results/ -- do not edit by hand"]
                    + bag.emit()) + "\n"
    path = os.path.join(root, "manuscript", "numbers.tex")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(txt)
    print(f"[numbers] {len(bag.v)} macros -> {path}")
    return path


if __name__ == "__main__":
    build("/home/ubuntu/co2_eml")
