#!/usr/bin/env python3
"""Print the decision-relevant results so the prose can be checked against them.

Answers the questions the paper claims to answer:
  * which learner family wins per benchmark, and by how much;
  * does any naive reference beat the machine-learning models;
  * is one-step-ahead skill positive against persistence everywhere;
  * does the selection pipeline help or hurt relative to the full pool;
  * does hyper-parameter search level ordering hold (H0 < H1 < H2 < H3);
  * how compact is the retained subset and is it stable across folds.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

RES = "/home/ubuntu/co2_eml/results"
KEYS = ["D1_CCPP", "D2_GT", "D3_IND", "D4_PLANT"]
pd.set_option("display.width", 200)


def rd(base, k):
    p = os.path.join(RES, f"{base}_{k}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    for k in KEYS:
        sota = rd("sota", k)
        refs = rd("references", k)
        print("=" * 78)
        print(k)
        if sota is None:
            print("   (sota not finished)")
            continue
        cols = [c for c in ["model", "rmse", "mae", "r2", "mape", "smape",
                            "medae", "fit_s", "pred_s", "n_features"]
                if c in sota.columns]
        print(sota.sort_values("rmse")[cols].to_string(index=False,
                                                      float_format="%0.4g"))
        if refs is not None:
            print("   references:")
            print(refs.to_string(index=False, float_format="%0.4g"))
        skill = rd("persistence_skill", k)
        if skill is not None:
            best = sota.sort_values("rmse").iloc[0]
            print(f"   best learner {best['model']}: RMSE {best['rmse']:.4g}")
            naive = (refs.sort_values("rmse").iloc[0]
                     if refs is not None and len(refs) else None)
            if naive is not None:
                print(f"   best reference {naive['model']}: "
                      f"RMSE {naive['rmse']:.4g} -> "
                      f"ML advantage "
                      f"{100*(1-best['rmse']/naive['rmse']):.1f}%")
        sel = os.path.join(RES, f"sel_summary_{k}.json")
        if os.path.exists(sel):
            d = json.load(open(sel))
            print(f"   pool {d.get('pool')} -> filter {d.get('stage1')} -> "
                  f"wrapper {d.get('stage2')} -> embedded {d.get('stage3')}")
        st = os.path.join(RES, f"stability_{k}.json")
        if os.path.exists(st):
            print(f"   fold-selection Jaccard {json.load(open(st)).get('jaccard'):.3f}")
        ab = rd("ablation_pipeline", k)
        if ab is not None and "variant" in ab:
            piv = ab.pivot_table(index="variant", values="rmse",
                                 aggfunc="min")
            print("   pipeline ablation (best RMSE per variant):")
            print(piv.to_string(float_format="%0.4g"))
        hp = rd("ablation_hp", k)
        if hp is not None:
            piv = hp.pivot_table(index="level", columns="model", values="rmse")
            print("   HP ablation RMSE by level x model:")
            print(piv.to_string(float_format="%0.4g"))
        dg = rd("diagnostics", k)
        if dg is not None:
            print("   residual diagnostics:")
            print(dg.to_string(index=False, float_format="%0.4g"))


if __name__ == "__main__":
    main()
