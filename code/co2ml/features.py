"""Task construction: candidate feature pools, targets and leakage-safe splits.

Three prediction regimes are used, chosen to match what each public source
can actually support:

nowcast  (D1)  station CO2 rate from the ambient state that drives the steam
               cycle.  The released UCI CCPP file is fold-permuted, so no
               temporal history exists; evaluation uses random block folds.
forecast (D2,D3) strictly causal one-step-ahead prediction:
               y_{t+1} = f( information available up to t ).
panel    (D4)  plant-year to plant-year forecasting: CO2 of a unit in year y
               is predicted from its own and its neighbours' history in y-1.

The candidate pool is deliberately broad (raw instruments, polynomial and
spline terms, psychrometric/ratio combinations, lagged and rolling
statistics, harmonic calendar terms, low-order interactions) which is exactly
what makes multi-stage selection necessary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import datasets as D

EF_CCGT = 0.367      # t CO2 / MWh  (IPCC Tier-1 NG factor at 55 % net eff.)

HORIZON = {"D1_CCPP": 0, "D2_GT": 1, "D3_IND": 1, "D4_PLANT": 1}
MODE = {"D1_CCPP": "nowcast", "D2_GT": "forecast", "D3_IND": "forecast",
        "D4_PLANT": "panel"}

# contemporaneous instrument block (predictors that a forecast can legitimately
# use because they are measured or predicted ahead of the target instant)
INST = {
    "D1_CCPP": ["at", "vac", "ap", "rh"],
    "D2_GT": ["at", "ap", "ah", "afdp", "gtep", "tit", "tat", "cdp"],
    "D3_IND": ["usage_kwh", "reactive_lag_kvarh", "reactive_lead_kvarh",
               "pf_lag", "pf_lead"],
    "D4_PLANT": [],
}
# history-only instruments (used as lags / rolling statistics for forecasting)
HIST = {
    "D1_CCPP": [],
    "D2_GT": ["co_mg_m3", "nox_mg_m3"],
    "D3_IND": [],
    "D4_PLANT": [],
}
CAT_PREFIX = {"D1_CCPP": (), "D2_GT": (), "D3_IND": ("ws_", "dw_", "lt_"),
              "D4_PLANT": ("fuel_", "cont_")}


def _cat(c: str, key: str) -> bool:
    return any(c.startswith(p) for p in CAT_PREFIX[key])


def _lagroll(s: pd.Series, name: str, out: dict, lags=(1, 2, 3),
             rolls=(3, 6), stats=("mean", "std"), trends=True):
    for lg in lags:
        out[f"{name}_lag{lg}"] = s.shift(lg)
    for w in rolls:
        for st in stats:
            out[f"{name}_r{st}{w}"] = getattr(s.rolling(w, min_periods=w),
                                               st)()
    if trends:
        out[f"{name}_diff1"] = s.diff(1)
        out[f"{name}_ewm6"] = s.ewm(span=6, min_periods=6).mean()


def _dew_point(at, rh):
    """Magnus formula, degrees C."""
    a, b = 17.625, 243.04
    g = np.log(np.clip(rh, 1e-3, 100.0) / 100.0) + a * at / (b + at)
    return b * g / (a - g)


def _wet_bulb(at, rh):
    """Stull's empirical wet-bulb temperature (C)."""
    r = np.clip(rh, 5.0, 99.0)
    return (at * np.arctan(0.151977 * np.sqrt(r + 8.313659))
            + np.arctan(at + r) - np.arctan(r - 1.676331)
            + 0.00391838 * r ** 1.5 * np.arctan(0.023101 * r) - 4.686035)


def _spline_basis(s: pd.Series, name: str, out: dict, k: int = 5):
    """Truncated-power spline basis on interior quantile knots."""
    kn = np.quantile(s, np.linspace(0.1, 0.9, k))
    rng = float(s.max() - s.min()) or 1.0
    for i, x in enumerate(kn):
        out[f"{name}_sp{i}"] = np.clip((s - x) / rng, 0.0, None)


# ---------------------------------------------------------------------------
# per-regime frames
# ---------------------------------------------------------------------------
def _nowcast_frame(key, df, tgt):
    feats: dict[str, pd.Series] = {}
    ins = [c for c in INST[key] if c in df.columns]
    for c in ins:
        feats[c] = df[c].astype(float)
    at, rh, ap, vac = (df.get("at"), df.get("rh"), df.get("ap"),
                       df.get("vac"))
    if at is not None and rh is not None:
        feats["dew_point"] = _dew_point(at.astype(float), rh.astype(float))
        feats["wet_bulb"] = _wet_bulb(at.astype(float), rh.astype(float))
        feats["at_rh"] = at.astype(float) * rh.astype(float)
        feats["at_minus_wb"] = at.astype(float) - feats["wet_bulb"]
        feats["rh_sq"] = rh.astype(float) ** 2
        feats["at_sq"] = at.astype(float) ** 2
    if ap is not None and at is not None:
        feats["air_density"] = ap.astype(float) / (at.astype(float) + 273.15)
        feats["ap_at"] = ap.astype(float) * at.astype(float)
    if vac is not None and at is not None:
        feats["vac_at"] = vac.astype(float) * at.astype(float)
        feats["vac_sq"] = vac.astype(float) ** 2
    for c in ins:
        _spline_basis(df[c].astype(float), c, feats, k=5)
    out = pd.DataFrame(feats, index=df.index)
    out["__t__"] = df[tgt].astype(float).values
    out["__y__"] = df[tgt].astype(float).values
    return out


def _forecast_frame(key, df, tgt):
    feats: dict[str, pd.Series] = {}
    t = df.get("tidx")
    if key == "D2_GT":
        h = t.astype(float)
        feats["hour_sin"] = np.sin(2 * np.pi * h / 24.0)
        feats["hour_cos"] = np.cos(2 * np.pi * h / 24.0)
        feats["month_sin"] = np.sin(2 * np.pi * df["month"].astype(float) / 12.0)
        feats["month_cos"] = np.cos(2 * np.pi * df["month"].astype(float) / 12.0)
    elif key == "D3_IND":
        hq = df["hour"].astype(float) * 4 + df["quarter"].astype(float)
        feats["slot_sin"] = np.sin(2 * np.pi * hq / 96.0)
        feats["slot_cos"] = np.cos(2 * np.pi * hq / 96.0)
        feats["doy_sin"] = np.sin(2 * np.pi * df["doy"].astype(float) / 365.25)
        feats["doy_cos"] = np.cos(2 * np.pi * df["doy"].astype(float) / 365.25)
    for c in INST[key]:
        if c in df.columns:
            feats[c] = df[c].astype(float)
    for c in INST[key] + HIST[key]:
        if c not in df.columns:
            continue
        _lagroll(df[c].astype(float), c, feats, lags=(1, 2, 3),
                 rolls=(3, 6), trends=(c in INST[key]))
    for c in HIST[key]:
        if c in df.columns:
            feats[c] = df[c].astype(float)
    y = df[tgt].astype(float)
    for lg in (1, 2, 3, 4, 6, 12, 24):
        feats[f"co2_lag{lg}"] = y.shift(lg)
    _lagroll(y, "co2", feats, lags=(1, 2), rolls=(3, 6, 12))
    if key == "D3_IND":
        for c in [c for c in df.columns if _cat(c, key)]:
            feats[c] = df[c].astype(float)
    out = pd.DataFrame(feats, index=df.index)
    out["__t__"] = y.values
    # negative shift: the target must be h steps *ahead* of every feature
    out["__y__"] = y.shift(-int(HORIZON[key])).values
    return out


def _panel_frame(key, df):
    p = df.sort_values(["gppd_idnr", "year"]).reset_index(drop=True)
    feats: dict[str, pd.Series] = {}
    feats["capacity_mw"] = p["capacity_mw"].astype(float)
    feats["log_capacity"] = np.log1p(p["capacity_mw"].astype(float))
    cy = pd.to_numeric(p["commissioning_year"], errors="coerce")
    feats["commissioning_year"] = cy.fillna(cy.median()).astype(float)
    feats["plant_age"] = (p["year"] - feats["commissioning_year"]).astype(float)
    feats["year"] = p["year"].astype(float)
    feats["latitude"] = p["latitude"].astype(float)
    feats["longitude"] = p["longitude"].astype(float)
    feats["other_count"] = p["other_count"].astype(float)
    feats["load_factor"] = p["load_factor"].astype(float)
    feats["ef"] = p["primary_fuel"].map(D.EF_T_PER_MWH).astype(float)
    g = p["generation_mwh"].astype(float)
    feats["log_gen_prev"] = np.log1p(g.shift(1))
    feats["log_gen_prev2"] = np.log1p(g.shift(2))
    feats["gen_growth_prev"] = g - g.shift(1)
    feats["gen_ratio_prev"] = g / g.shift(1)
    feats["lf_prev"] = p["load_factor"].shift(1)
    feats["cap_prev"] = p["capacity_mw"].shift(1).astype(float)
    feats["log_cap_prev"] = np.log1p(p["capacity_mw"].shift(1).astype(float))
    for c in [c for c in p.columns if c.startswith(("fuel_", "cont_"))]:
        feats[c] = p[c].astype(float)
    y = p["co2_kt"].astype(float)
    feats["co2_prev"] = y.shift(1)
    feats["co2_prev2"] = y.shift(2)
    feats["co2_gmean2"] = y.shift(1).rolling(2, min_periods=1).mean()
    feats["co2_gstd2"] = y.shift(1).rolling(2, min_periods=2).std()
    feats["co2_growth_prev"] = y.shift(1) - y.shift(2)
    feats["co2_ratio_prev"] = y.shift(1) / y.shift(2)
    feats["ci_prev"] = y.shift(1) / g.shift(1)
    out = pd.DataFrame(feats, index=p.index)
    out["__plant__"] = p["gppd_idnr"].values
    out["__time__"] = p["year"].astype(float).values
    out["__t__"] = y.values
    out["__y__"] = y.shift(-1).values
    return out


# ---------------------------------------------------------------------------
def build_frame(key: str) -> pd.DataFrame:
    raw = D.get(key)
    mode = MODE[key]
    df = raw.copy()
    if key == "D1_CCPP":
        df["co2_t_per_h"] = df["net_output_mwh"].astype(float) * EF_CCGT
        tgt = "co2_t_per_h"
    elif key == "D2_GT":
        df["co2_t_per_h"] = df["tey"].astype(float) * EF_CCGT
        tgt = "co2_t_per_h"
    else:
        tgt = raw.attrs["target"]

    if mode == "nowcast":
        out = _nowcast_frame(key, df, tgt)
    elif mode == "panel":
        out = _panel_frame(key, df)
    else:
        out = _forecast_frame(key, df, tgt)
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out.reset_index(drop=True)
    feats = [c for c in out.columns if not c.startswith("__")]
    out.attrs.update(dict(key=key, mode=mode, target=tgt,
                          horizon=HORIZON[key], units=raw.attrs["units"],
                          features=feats))
    return out


# ---------------------------------------------------------------------------
def drop_constant(F: pd.DataFrame, cols) -> list:
    """Degeneracy screen with first-occurrence de-duplication."""
    seen, keep = set(), []
    for c in cols:
        if c in seen:
            continue
        seen.add(c)
        s = F[c]
        if isinstance(s, pd.DataFrame):
            continue
        if s.nunique(dropna=True) > 2 and np.isfinite(s.std()) and s.std() > 0:
            keep.append(c)
    return keep


def expand_pool(F: pd.DataFrame, max_inter: int = 24, max_sq: int = 25) -> pd.DataFrame:
    """Add squared terms and the strongest low-order interactions.

    Interaction screening uses the training block only, so the pool itself is
    not fitted on the hold-out (see ``holdout_split``).
    """
    key = F.attrs["key"]
    cols = list(F.attrs["features"])
    numeric = [c for c in cols if not _cat(c, key)]
    tr_idx, _ = holdout_split(F)
    # squared terms only for the most informative instruments (training block)
    ytr0 = F.iloc[tr_idx]["__y__"].to_numpy(float)
    sc0 = {}
    for c in numeric:
        v = np.nan_to_num(F[c].iloc[tr_idx].to_numpy(float), nan=0.0)
        if v.std() > 0:
            sc0[c] = abs(float(np.corrcoef(v, ytr0)[0, 1]))
    top_sq = [c for c, _ in sorted(sc0.items(), key=lambda x: -x[1])[:max_sq]]
    new: dict[str, pd.Series] = {}
    for c in top_sq:
        new[f"{c}_sq"] = F[c] ** 2
    ytr = F.iloc[tr_idx]["__y__"].to_numpy(float)
    base = [c for c in top_sq if F[c].std() > 0]
    cand: dict[str, float] = {}
    ycen = np.nan_to_num(ytr - ytr.mean())
    for i, a in enumerate(base):
        va = np.nan_to_num(F[a].iloc[tr_idx].to_numpy(float))
        va = va - va.mean()
        for b in base[i + 1:]:
            vb = np.nan_to_num(F[b].iloc[tr_idx].to_numpy(float))
            vb = vb - vb.mean()
            prod = va * vb
            den = (np.linalg.norm(prod) * np.linalg.norm(ycen)) or 1.0
            cand[f"{a}*{b}"] = abs(float(prod @ ycen) / den)
    ranked = sorted(cand.items(), key=lambda x: -x[1])[:max_inter]
    for k, _ in ranked:
        a, b = k.split("*")
        new[k] = F[a] * F[b]
    out = pd.concat([F, pd.DataFrame(new, index=F.index)], axis=1)
    keep = drop_constant(out, cols + list(new.keys()))
    extra = [c for c in ("__time__", "__t__", "__y__", "__plant__")
             if c in out.columns]
    out = out[keep + extra]
    out.attrs.update(F.attrs)
    out.attrs["features"] = keep
    out.attrs["interactions"] = [k for k, _ in ranked]
    return out


# ---------------------------------------------------------------------------
# leakage-safe splitting
# ---------------------------------------------------------------------------
def block_folds(F: pd.DataFrame, n_folds: int = 5, seed: int = 0):
    """Contiguous folds for sequences; random blocks for nowcast/panel."""
    n = len(F)
    mode = F.attrs["mode"]
    if mode == "nowcast":
        idx = np.arange(n)
        np.random.default_rng(seed).shuffle(idx)
        parts = [np.asarray(p) for p in np.array_split(idx, n_folds)]
        out = []
        for k in range(len(parts)):
            va = parts[k]
            tr = np.concatenate([p for j, p in enumerate(parts) if j != k])
            out.append((tr, va))
        return out
    if mode == "panel":
        plants = F["__plant__"].unique()
        rng = np.random.default_rng(seed)
        pl = plants.copy()
        rng.shuffle(pl)
        parts = np.array_split(pl, n_folds)
        out = []
        for k in range(n_folds):
            va = np.where(np.isin(F["__plant__"], parts[k]))[0]
            tr = np.where(~np.isin(F["__plant__"], parts[k]))[0]
            out.append((tr, va))
        return out
    edges = np.linspace(int(n * 0.35), n, n_folds + 1).astype(int)
    return [(np.arange(0, edges[k]), np.arange(edges[k], edges[k + 1]))
            for k in range(n_folds)]


def prechain_splits(F: pd.DataFrame, n_folds: int = 5, seed: int = 0):
    """Expanding-window folds for causal regimes, block folds otherwise."""
    n = len(F)
    mode = F.attrs["mode"]
    if mode in ("nowcast", "panel"):
        return block_folds(F, n_folds, seed)
    edges = np.linspace(int(n * 0.30), n, n_folds + 1).astype(int)
    return [(np.arange(0, edges[k]), np.arange(edges[k], edges[k + 1]))
            for k in range(n_folds)]


def holdout_split(F: pd.DataFrame, test_frac: float = 0.25, seed: int = 7):
    n = len(F)
    mode = F.attrs["mode"]
    if mode == "nowcast":
        idx = np.arange(n)
        np.random.default_rng(seed).shuffle(idx)
        cut = int(round(n * (1 - test_frac)))
        return idx[:cut], idx[cut:]
    if mode == "panel":
        plants = np.asarray(F["__plant__"].unique())
        rng = np.random.default_rng(seed)
        pl = plants.copy()
        rng.shuffle(pl)
        cut = int(round(len(pl) * (1 - test_frac)))
        tr = np.where(np.isin(F["__plant__"], pl[:cut]))[0]
        te = np.where(np.isin(F["__plant__"], pl[cut:]))[0]
        return tr, te
    cut = int(round(n * (1 - test_frac)))
    return np.arange(0, cut), np.arange(cut, n)
