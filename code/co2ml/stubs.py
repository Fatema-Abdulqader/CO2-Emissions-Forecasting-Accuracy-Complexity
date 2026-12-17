"""Compilable placeholders for artefacts that have not been generated yet.

Lets the manuscript build (and be proof-read) while benchmarks are still
running; real tables/figures overwrite the stubs in place.
"""
from __future__ import annotations

import os
import re

STAMP = "% pending artefact generation"


REAL_LABELS = {
    "tab_dataset_profile": "datasets",
    "tab_selection_stages": "selection",
    "tab_retained_features": "retained",
    "tab_hyperparams": "hyperparams",
    "tab_ablation_pipeline": "ablation-pipeline",
    "tab_ablation_hp": "ablation-hp",
    "tab_hp_summary": "ablation-hp-summary",
    "tab_sota": "sota",
    "tab_runtime": "runtime",
    "tab_diagnostics": "diagnostics",
    "tab_normality": "normality",
    "tab_significance": "significance",
    "tab_notation": "notation",
    "tab_error_bands": "bands",
    "tab_persistence_skill": "skill",
    "tab_feature_time": "featime",
    "tab_execution_summary": "execution",
}


def _label(base: str) -> str:
    if base in REAL_LABELS:
        return REAL_LABELS[base]
    for i in ("1", "2", "3", "4"):
        if base.endswith("_D" + i):
            # must match the keys used by co2ml/tables.py: the confusion
            # tables are labelled conf-d<i>, the sample tables samples-d<i>
            pref = "conf-d" if "confusion" in base else "samples-d"
            return pref + i
    lab = base.replace("tab_", "").lower()
    for full, short in (("d1_ccpp", "d1"), ("d2_gt", "d2"),
                        ("d3_ind", "d3"), ("d4_plant", "d4")):
        lab = lab.replace(full, short)
    return lab


def table_stub(path: str, base: str) -> None:
    name = base.replace("tab_", "").replace("_", " ")
    lines = [
        STAMP,
        r"\begin{table*}[!t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{@{}l@{}}",
        r"\toprule",
        r"results pending \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Temporary placeholder for " + name + ".}",
        r"\label{tab:" + _label(base) + "}",
        r"\end{table*}",
        "",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def missing_tables(root: str, out_dir: str):
    """Create stubs for every table the manuscript inputs but lacks."""
    floats = os.path.join(root, "manuscript", "floats.tex")
    if not os.path.exists(floats):
        return []
    names = re.findall(r"\\input\{(tables/[A-Za-z0-9_]+\.tex)\}",
                       open(floats).read())
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for n in names:
        path = os.path.join(out_dir, os.path.basename(n))
        if os.path.exists(path):
            continue
        base = os.path.basename(n).replace(".tex", "")
        table_stub(path, base)
        made.append(base)
    return made


def stale_stubs(out_dir: str):
    """List files that are still placeholders (for the final check)."""
    out = []
    for f in sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []:
        if f.endswith(".tex") and open(os.path.join(out_dir, f)).read(40) \
                .startswith(STAMP):
            out.append(f)
    return out
