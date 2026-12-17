"""Dataset acquisition and harmonisation.

Four publicly available benchmarks are used.  Every target is a CO2 quantity:

D1  CCPP-CO2   UCI Combined Cycle Power Plant (9 568 hourly records).
               Hourly CO2 emission rate is obtained from the measured net
               electrical output with the IPCC Tier-1 emission factor for
               natural gas (EF = 0.374 t CO2 / MWh, i.e. 56.1 kg/GJ at a
               54 % thermal efficiency).
D2  GT-CO2     UCI Gas Turbine CO and NOx Emission Data Set (36 733 hourly
               records, 2009-2015, a real Turkish combined-cycle plant).
               Hourly CO2 emission rate from the measured gross output (TEY)
               with the same Tier-1 factor; the continuously measured stack
               pollutants CO and NOx are retained as co-measurement features.
D3  IND-CO2    UCI Steel Industry Energy Consumption (35 040 quarter-hourly
               records).  Metered CO2 (t CO2 per 15 min interval) reported
               directly by the energy-management system.
D4  PLANT-CO2  WRI Global Power Plant Database, plant-year panel (fossil
               thermal units with metered generation 2013-2019).  Annual CO2
               (kt) = metered generation x fuel-specific IPCC Tier-1 factor.

The derivations are deterministic and documented so that every number in the
manuscript can be reproduced from the raw public files.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
PRO = os.path.join(ROOT, "data", "processed")
os.makedirs(PRO, exist_ok=True)

# ---------------------------------------------------------------------------
# IPCC 2006 Tier-1 default CO2 emission factors, converted to t CO2 / MWh of
# net electricity with plant-specific net efficiencies (EF_kg_GJ * 3.6 / eff).
# ---------------------------------------------------------------------------
EF_T_PER_MWH = {
    "Gas": 0.374,          # 56.1 kg/GJ @ 54 %  (CCGT)
    "Coal": 0.920,         # 94.6 kg/GJ @ 37 %  (sub-critical steam)
    "Oil": 0.762,          # 74.1 kg/GJ @ 35 %
    "Petcoke": 0.850,
    "Cogeneration": 0.500,  # mixed fossil units, mean of gas/oil
    "Jet": 0.374,
}

# Hourly CO2 factor applied to the two measured-output time series (gas units)
EF_GAS_T_PER_MWH = EF_T_PER_MWH["Gas"]


def _tmp_co2(power_mwh: pd.Series, ef: float = EF_GAS_T_PER_MWH) -> pd.Series:
    """Convert electrical output (MWh) to CO2 emission rate (t)."""
    return (power_mwh.astype(float) * ef).clip(lower=0.0)


# ---------------------------------------------------------------------------
# D1 -- UCI Combined Cycle Power Plant
# ---------------------------------------------------------------------------
def load_ccpp() -> pd.DataFrame:
    p = os.path.join(RAW, "ccpp", "CCPP", "Folds5x2_pp.xlsx")
    df = pd.read_excel(p)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"AT": "at", "V": "vac", "AP": "ap", "RH": "rh",
                            "PE": "net_output_mwh"})
    df["hour"] = np.arange(len(df)) % 24
    df["day"] = np.arange(len(df)) // 24
    df["tidx"] = np.arange(len(df))
    df["co2_t_per_h"] = _tmp_co2(df["net_output_mwh"])
    df["unit"] = "CCPP-A"
    num = ["at", "vac", "ap", "rh", "net_output_mwh", "hour", "day"]
    return _finalise(df, "D1_CCPP", num, target="co2_t_per_h",
                     time_col="tidx", kind="timeseries",
                     units="t CO2 / h")


# ---------------------------------------------------------------------------
# D2 -- UCI Gas Turbine CO and NOx Emission Data Set
# ---------------------------------------------------------------------------
_GT_RENAME = {"AT": "at", "AP": "ap", "AH": "ah", "AFDP": "afdp",
              "GTEP": "gtep", "TIT": "tit", "TAT": "tat", "TEY": "tey",
              "CDP": "cdp", "CO": "co_mg_m3", "NOX": "nox_mg_m3"}


def load_gasturbine() -> pd.DataFrame:
    frames = []
    for y in (2011, 2012, 2013, 2014, 2015):
        p = os.path.join(RAW, "gasturbine", f"gt_{y}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["year_raw"] = y
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns=_GT_RENAME)
    df["hour"] = np.arange(len(df)) % 24
    df["day"] = np.arange(len(df)) // 24
    df["month"] = (np.arange(len(df)) % 8760) // 730
    df["tidx"] = np.arange(len(df))
    df["co2_t_per_h"] = _tmp_co2(df["tey"])
    num = ["at", "ap", "ah", "afdp", "gtep", "tit", "tat", "tey", "cdp",
           "co_mg_m3", "nox_mg_m3", "hour", "day", "month"]
    return _finalise(df, "D2_GT", num, target="co2_t_per_h",
                     time_col="tidx", kind="timeseries",
                     units="t CO2 / h")


# ---------------------------------------------------------------------------
# D3 -- UCI Steel Industry Energy Consumption (metered CO2)
# ---------------------------------------------------------------------------
def load_steel() -> pd.DataFrame:
    p = os.path.join(RAW, "steel", "Steel_industry_data.csv")
    df = pd.read_csv(p, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    ren = {"Usage_kWh": "usage_kwh",
           "Lagging_Current_Reactive.Power_kVarh": "reactive_lag_kvarh",
           "Leading_Current_Reactive_Power_kVarh": "reactive_lead_kvarh",
           "CO2(tCO2)": "co2_t_per_15min",
           "Lagging_Current_Power_Factor": "pf_lag",
           "Leading_Current_Power_Factor": "pf_lead",
           "NSM": "nsm", "WeekStatus": "week_status",
           "Day_of_week": "day_of_week", "Load_Type": "load_type"}
    df = df.rename(columns=ren)
    ts = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    df["hour"] = ts.dt.hour
    df["quarter"] = ts.dt.minute // 15
    df["dow"] = ts.dt.dayofweek
    df["doy"] = ts.dt.dayofyear
    df["tidx"] = np.arange(len(df))
    # one-hot categorical block
    for col, prefix in (("week_status", "ws"), ("day_of_week", "dw"),
                        ("load_type", "lt")):
        d = pd.get_dummies(df[col], prefix=prefix, dtype=float)
        df = pd.concat([df, d], axis=1)
    df["co2_rate_t_per_h"] = df["co2_t_per_15min"] * 4.0
    cat_cols = [c for c in df.columns if c.startswith(("ws_", "dw_", "lt_"))]
    num = (["usage_kwh", "reactive_lag_kvarh", "reactive_lead_kvarh",
            "pf_lag", "pf_lead", "hour", "quarter", "dow", "doy"]
           + cat_cols)
    return _finalise(df, "D3_IND", num, target="co2_t_per_15min",
                     time_col="tidx", kind="timeseries",
                     units="t CO2 / 15 min")


# ---------------------------------------------------------------------------
# D4 -- WRI Global Power Plant Database (plant-year panel, fossil units)
# ---------------------------------------------------------------------------
def load_gppd() -> pd.DataFrame:
    p = os.path.join(RAW, "gppd.csv")
    df = pd.read_csv(p, low_memory=False)
    gen_cols = [f"generation_gwh_{y}" for y in range(2013, 2020)]
    keep = df[df["primary_fuel"].isin(EF_T_PER_MWH.keys())].copy()
    rows = []
    keep["other_count"] = (keep[["other_fuel1", "other_fuel2", "other_fuel3"]]
                           .notna().sum(axis=1))
    keep["commissioning_year"] = pd.to_numeric(keep["commissioning_year"],
                                               errors="coerce")
    for y, c in enumerate(gen_cols, start=2013):
        g = pd.to_numeric(keep[c], errors="coerce")
        sub = keep.assign(generation_mwh=g * 1000.0, year=y)
        sub = sub[sub["generation_mwh"].notna() & (sub["generation_mwh"] > 0)]
        rows.append(sub)
    panel = pd.concat(rows, ignore_index=True)

    ef = panel["primary_fuel"].map(EF_T_PER_MWH).astype(float)
    panel["co2_kt"] = panel["generation_mwh"] * ef / 1000.0
    panel["plant_age"] = panel["year"] - panel["commissioning_year"]
    panel["capacity_mw"] = pd.to_numeric(panel["capacity_mw"], errors="coerce")
    panel["load_factor"] = (panel["generation_mwh"] /
                            (panel["capacity_mw"] * 8760.0)).clip(0, 1.5)
    panel["log_capacity"] = np.log1p(panel["capacity_mw"])
    panel["log_gen_lag1"] = np.log1p(panel["generation_mwh"])

    # previous-year generation as an autoregressive predictor
    panel = panel.sort_values(["gppd_idnr", "year"])
    panel["gen_lag1"] = panel.groupby("gppd_idnr")["generation_mwh"].shift(1)
    panel["gen_lag2"] = panel.groupby("gppd_idnr")["generation_mwh"].shift(2)
    panel["gen_chg_lag1"] = panel["generation_mwh"] - panel["gen_lag1"]
    panel["co2_lag1"] = panel.groupby("gppd_idnr")["co2_kt"].shift(1)
    panel = panel.dropna(subset=["gen_lag1"])

    fuel = pd.get_dummies(panel["primary_fuel"], prefix="fuel", dtype=float)
    panel = pd.concat([panel, fuel], axis=1)
    fuel_cols = [c for c in panel.columns if c.startswith("fuel_")]

    # coarse geography block (continent from ISO-3 country code prefix map)
    region = _continent_map()
    panel["continent"] = panel["country"].map(region).fillna("Other")
    cont = pd.get_dummies(panel["continent"], prefix="cont", dtype=float)
    panel = pd.concat([panel, cont], axis=1)
    cont_cols = [c for c in panel.columns if c.startswith("cont_")]

    num = (["year", "capacity_mw", "log_capacity", "commissioning_year",
            "plant_age", "load_factor", "generation_mwh", "gen_lag1",
            "gen_lag2", "gen_chg_lag1", "co2_lag1", "latitude", "longitude",
            "other_count"] + fuel_cols + cont_cols)
    return _finalise(panel, "D4_PLANT", num, target="co2_kt",
                     time_col="year", kind="panel", units="kt CO2 / yr",
                     extra=("gppd_idnr", "year", "primary_fuel",
                            "country_long", "generation_mwh"))


_CONT = {"USA": "NA", "CAN": "NA", "MEX": "NA", "DEU": "EU", "FRA": "EU",
         "GBR": "EU", "ITA": "EU", "ESP": "EU", "POL": "EU", "NLD": "EU",
         "BEL": "EU", "AUT": "EU", "CHE": "EU", "CZE": "EU", "ROU": "EU",
         "GRC": "EU", "HUN": "EU", "BGR": "EU", "SVK": "EU", "SVN": "EU",
         "HRV": "EU", "PRT": "EU", "DNK": "EU", "SWE": "EU", "FIN": "EU",
         "NOR": "EU", "IRL": "EU", "LTU": "EU", "LVA": "EU", "EST": "EU",
         "UKR": "EU", "TUR": "AS", "RUS": "EU", "CHN": "AS", "IND": "AS",
         "JPN": "AS", "KOR": "AS", "IDN": "AS", "MYS": "AS", "THA": "AS",
         "VNM": "AS", "PHL": "AS", "PAK": "AS", "BGD": "AS", "SAU": "AS",
         "ARE": "AS", "IRQ": "AS", "IRN": "AS", "KAZ": "AS", "TWN": "AS",
         "ZAF": "AF", "EGY": "AF", "DZA": "AF", "MAR": "AF", "NGA": "AF",
         "ETH": "AF", "KEN": "AF", "GHA": "AF", "TZA": "AF",
         "BRA": "SA", "ARG": "SA", "CHL": "SA", "COL": "SA", "VEN": "SA",
         "PER": "SA", "ECU": "SA", "BOL": "SA", "PRY": "SA", "URY": "SA",
         "AUS": "OC", "NZL": "OC", "ISR": "AS", "JOR": "AS", "OMN": "AS",
         "KWT": "AS", "QAT": "AS", "BHR": "AS", "LBN": "AS", "CUB": "NA",
         "DOM": "NA", "GTM": "NA", "CRI": "NA", "PAN": "NA", "JAM": "NA",
         "TTO": "NA", "NGA": "AF", "MDG": "AF", "SEN": "AF", "AGO": "AF",
         "MOZ": "AF", "CMR": "AF", "CIV": "AF", "NER": "AF", "MLI": "AF",
         "BFA": "AF", "TUN": "AF", "LBY": "AF", "SDN": "AF", "ZMB": "AF",
         "ZWE": "AF", "NAM": "AF", "BWA": "AF", "UGA": "AF", "RWA": "AF",
         "MWI": "AF", "GAB": "AF", "COG": "AF", "COD": "AF", "AFG": "AS",
         "LKA": "AS", "NPL": "AS", "MMR": "AS", "KHM": "AS", "LAO": "AS",
         "MNG": "AS", "UZB": "AS", "TKM": "AS", "TJK": "AS", "KGZ": "AS",
         "AZE": "AS", "GEO": "AS", "ARM": "AS", "BLR": "EU", "MDA": "EU",
         "SRB": "EU", "BIH": "EU", "MKD": "EU", "ALB": "EU", "MNE": "EU",
         "XKX": "EU", "MLT": "EU", "CYP": "EU", "ISL": "EU", "LUX": "EU",
         "CYM": "NA", "BMU": "NA"}


def _continent_map():
    return _CONT


# ---------------------------------------------------------------------------
def _finalise(df: pd.DataFrame, name: str, num_cols, target: str,
              time_col: str, kind: str, units: str,
              extra: tuple = ()) -> pd.DataFrame:
    """Order columns consistently and drop unusable rows."""
    seen, feats = set(), []
    for c in num_cols:
        if c in df.columns and c not in seen:
            seen.add(c)
            feats.append(c)
    if time_col in seen:
        time_col = None
    keep = feats + [target]
    for c in list(time_col and [time_col] or []) + list(extra):
        if c in df.columns and c not in keep:
            keep.append(c)
    out = df[keep]
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=[target])
    out = out.reset_index(drop=True)
    out.attrs.update(dict(name=name, features=feats, target=target,
                          time_col=time_col, kind=kind, units=units,
                          n_rows=len(out)))
    return out


DATASETS = {
    "D1_CCPP": load_ccpp,
    "D2_GT": load_gasturbine,
    "D3_IND": load_steel,
    "D4_PLANT": load_gppd,
}


def get(key: str, cache: bool = True) -> pd.DataFrame:
    """Load dataset ``key``; write/read a parquet cache in data/processed."""
    path = os.path.join(PRO, f"{key}.parquet")
    if cache and os.path.exists(path):
        df = pd.read_parquet(path)
        meta = _meta(key)
        df.attrs.update(meta)
        return df
    df = DATASETS[key]()
    if cache:
        df.to_parquet(path)
    _write_meta(key, df.attrs)
    return df


_META_PATH = os.path.join(PRO, "meta.json")


def _meta(key):
    import json
    if os.path.exists(_META_PATH):
        with open(_META_PATH) as fh:
            return json.load(fh).get(key, {})
    return {}


def _write_meta(key, attrs):
    import json
    d = {}
    if os.path.exists(_META_PATH):
        with open(_META_PATH) as fh:
            d = json.load(fh)
    d[key] = {k: v for k, v in attrs.items()}
    with open(_META_PATH, "w") as fh:
        json.dump(d, fh, indent=1)


def summary_table() -> pd.DataFrame:
    rows = []
    for key in DATASETS:
        df = get(key)
        m = df.attrs
        rows.append(dict(dataset=m["name"], rows=m["n_rows"],
                         features=len(m["features"]), target=m["target"],
                         units=m["units"], task=m["kind"],
                         t_min=float(df[m["target"]].min()),
                         t_max=float(df[m["target"]].max()),
                         t_mean=float(df[m["target"]].mean()),
                         t_std=float(df[m["target"]].std())))
    return pd.DataFrame(rows)
