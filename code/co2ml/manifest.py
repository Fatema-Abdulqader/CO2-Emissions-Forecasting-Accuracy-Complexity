"""Machine-readable reproducibility manifest for the appendix.

Collects package versions, dataset provenance (file, size, SHA-256 prefix) and
host details, and renders them as two compact LaTeX tables.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys

import numpy as np
import pandas as pd


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def collect(root):
    import sklearn
    import scipy
    opt = {}
    for name in ("xgboost", "lightgbm", "shap", "torch", "statsmodels"):
        try:
            opt[name] = __import__(name).__version__
        except Exception:
            opt[name] = "not installed"
    src = [
        ("D1", "UCI 294 combined-cycle power plant", "ccpp.zip"),
        ("D2", "UCI 551 gas turbine CO and NOx", "gasturbine.zip"),
        ("D3", "UCI 851 steel-industry energy use", "steel.zip"),
        ("D4", "WRI Global Power Plant Database v1.3.0", "gppd.csv"),
    ]
    rows = []
    for key, name, fn in src:
        p = os.path.join(root, "data", "raw", fn)
        if os.path.exists(p):
            rows.append(dict(key=key, source=name, file=fn,
                             size_mb=os.path.getsize(p) / 1e6,
                             sha=_sha(p)))
    env = [("Python", sys.version.split()[0]),
           ("Platform", f"{platform.system()} {platform.machine()}"),
           ("Linux kernel", platform.release()),
           ("CPU cores", str(os.cpu_count())),
           ("NumPy", np.__version__),
           ("pandas", pd.__version__),
           ("scikit-learn", sklearn.__version__),
           ("SciPy", scipy.__version__),
           ("XGBoost", opt["xgboost"]),
           ("LightGBM", opt["lightgbm"]),
           ("SHAP", opt["shap"]),
           ("PyTorch (CPU)", opt["torch"]),
           ("statsmodels", opt["statsmodels"]),
           ("Random seed", "0 (all learners, samplers, folds)")]
    return rows, env


DATASET_TEMPLATE = """% AUTO-GENERATED dataset provenance
\\begin{table}[!t]
\\centering
\\scriptsize
\\caption{Dataset provenance. The SHA-256 prefix pins the exact raw download
used for every number in this paper.}
\\label{tab:manifest}
\\begin{tabularx}{\\columnwidth}{@{}lXl@{}}
\\toprule
\\textbf{ID} & \\textbf{Source, file and size} & \\textbf{SHA} \\\\
\\midrule
{rows}
\\bottomrule
\\end{tabularx}
\\end{table}
"""

ENV_TEMPLATE = """% AUTO-GENERATED execution environment
\\begin{table}[!t]
\\centering
\\scriptsize
\\caption{Execution environment. All learners, samplers and fold constructions
use the recorded seed with thread counts pinned; no GPU is used.}
\\label{tab:environment}
\\begin{tabular}{@{}ll@{}}
\\toprule
\\textbf{Component} & \\textbf{Value} \\\\
\\midrule
{rows}
\\bottomrule
\\end{tabular}
\\end{table}
"""


def emit(root, out_dir=None):
    out_dir = out_dir or os.path.join(root, "manuscript", "tables")
    rows, env = collect(root)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"datasets": rows, "environment": dict(env)},
              open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    dlines = "\n".join(
        "\\ \\textbf{%s} & %s, \\texttt{%s}, %.1f\\,MB & \\texttt{%s} \\\\"
        % (r["key"], esc(r["source"]), esc(r["file"]), r["size_mb"],
           r["sha"][:8]) for r in rows)
    elines = "\n".join("\\ " + esc(n) + " & " + esc(v) + " \\\\"
                       for n, v in env)
    out = (DATASET_TEMPLATE.replace("{rows}", dlines) + "\n"
           + ENV_TEMPLATE.replace("{rows}", elines))
    path = os.path.join(out_dir, "tab_manifest.tex")
    open(path, "w").write(out)
    print(f"[manifest] {len(rows)} datasets, {len(env)} environment rows "
          f"-> {path}")
    return path


if __name__ == "__main__":
    emit("/home/ubuntu/co2_eml")
