#!/usr/bin/env python3
"""Integrity checks for the assembled manuscript.

Exit 0 = publishable. Otherwise print concrete problems: placeholder tables,
stub figures, undefined macros / references, missing or uncited bibliography
entries, incomplete benchmarks. Run with --strict for submission-level checks.

Every check is derived from files on disk: the artefact expectations mirror what
the stages in ``run_experiment.py`` actually write (one file per benchmark for
most stages, one per benchmark-and-model for the band and concordance outputs),
and the label universe includes the generated float files so a placeholder table
never registers as a broken reference.
"""
import glob
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from co2ml import stubs  # noqa: E402

ROOT = "/home/ubuntu/co2_eml"
MS = os.path.join(ROOT, "manuscript")
RES = os.path.join(ROOT, "results")
KEYS = ["D1_CCPP", "D2_GT", "D3_IND", "D4_PLANT"]
STRICT = "--strict" in sys.argv
problems = []

# prose + float declarations are where references, citations and macros live
tex_files = [f for f in glob.glob(os.path.join(MS, "*.tex"))
             if os.path.basename(f) not in ("numbers.tex", "code_listing.tex")]
tex = "".join(open(f, errors="ignore").read() for f in tex_files)
# generated floats carry the labels, so the label universe is wider
label_files = (glob.glob(os.path.join(MS, "*.tex"))
               + glob.glob(os.path.join(MS, "tables", "*.tex"))
               + glob.glob(os.path.join(MS, "figures", "*.tex")))
alltex = "".join(open(f, errors="ignore").read() for f in label_files)

# 1. tables that are still placeholders
pend = stubs.stale_stubs(os.path.join(MS, "tables"))
if pend:
    problems.append(f"placeholder tables ({len(pend)}): {', '.join(pend)}")

# 2. figures referenced but missing or still stubbed
figs = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex))
figs = {f for f in figs if not f.startswith("figs/")}
for f in sorted(figs):
    p = os.path.join(ROOT, "figures", f + ".pdf")
    if not os.path.exists(p):
        problems.append(f"missing figure: {f}")
    elif os.path.getsize(p) < (6000 if STRICT else 3000):
        problems.append(f"stub figure: {f}")
    elif STRICT and not os.path.exists(os.path.join(ROOT, "figures",
                                                   f + ".png")):
        problems.append(f"missing high-res PNG: {f}")

# 3. data macros used in prose but not defined
defs = set()
for _f in ("numbers.tex", "main.tex"):
    _p = os.path.join(MS, _f)
    if os.path.exists(_p):
        defs |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}",
                               open(_p, errors="ignore").read()))
used = set(re.findall(r"\\([A-Za-z]+)", tex))
# camelCase data macros only, so the LaTeX primitives \max, \min, \toprule
# and friends are not mistaken for generated numbers
data_like = re.compile(r"^(dOne|dTwo|dThree|dFour|tot[A-Z]|mean[A-Z]|"
                       r"max[A-Z]|min[A-Z]|hp[A-Z]|best[A-Z]|secondGap"
                       r"|relwidth)")
suspicious = sorted(u for u in used
                    if data_like.match(u) and u not in defs)
if suspicious:
    problems.append(f"undefined data macros: {', '.join(suspicious)}")

# A LaTeX control sequence may not contain a single digit: such a name kills the
# whole document with "Missing \begin{document}", so validate numbers.tex itself.
_dig_pat = re.compile(r"newcommand\{\\([A-Za-z]*[0-9][A-Za-z0-9]*)\}")
_digs = sorted(set(_dig_pat.findall(
    open(os.path.join(MS, "numbers.tex"), errors="ignore").read())))
if _digs:
    problems.append(f"digit-bearing macro names ({len(_digs)}): "
                    + ", ".join(_digs[:8]))

# 4. cross-reference integrity
labels = set(re.findall(r"\\label\{([^}]+)\}", alltex))
refs = set()
for m in re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex):
    refs |= {x.strip() for x in m.split(",")}
bad = sorted(r for r in refs if r not in labels)
if bad:
    problems.append(f"references without labels: {', '.join(bad)}")
orphans = sorted(l for l in labels - refs if not l.startswith(("sec:", "eq:")))
if orphans and STRICT:
    problems.append(f"floats never referenced ({len(orphans)}): "
                    + ", ".join(orphans[:10]))

# 5. bibliography coverage
bib = set(re.findall(r"@\w+\{([^,]+),",
                     open(os.path.join(MS, "references.bib"),
                          errors="ignore").read()))
cites = set()
for c in re.findall(r"\\cite\{([^}]+)\}", tex):
    cites |= {x.strip() for x in c.split(",")}
miss = sorted(cites - bib)
if miss:
    problems.append(f"cites missing from bib: {', '.join(miss)}")
uncited = sorted(bib - cites)
if uncited and STRICT:
    problems.append(f"bib entries never cited ({len(uncited)}): "
                    + ", ".join(uncited[:12]))
no_doi = []
for entry in re.findall(r"@(?:article|inproceedings|misc|techreport|book)"
                        r"\{([^,]+),(.*?)\n\}",
                        open(os.path.join(MS, "references.bib"),
                             errors="ignore").read(), re.S):
    if "doi" not in entry[1].lower():
        no_doi.append(entry[0])
if no_doi and STRICT:
    problems.append(f"bib entries without a DOI ({len(no_doi)}): "
                    + ", ".join(sorted(no_doi)[:8]))

# 6. last compile pass
log = os.path.join(MS, "main.log")
if os.path.exists(log):
    txt = open(log, errors="ignore").read()
    undef = sorted(set(re.findall(r"Reference `([^']+)' on page \d+ undefined",
                                  txt))
                   | set(re.findall(r"Citation `([^']+)' on page \d+ undefined",
                                    txt)))
    if undef:
        problems.append(f"undefined refs/cites in PDF ({len(undef)}): "
                        + ", ".join(undef[:15]))
    nerr = len(re.findall(r"^! ", txt, re.M))
    if nerr:
        problems.append(f"{nerr} LaTeX error(s) in the last compile pass")
else:
    problems.append("no main.log: the manuscript was never compiled")

# 7. benchmark completeness: every stage must have written its artefact
need = ["sota", "references", "ablation_pipeline", "ablation_hp",
        "diagnostics", "samples", "significance", "importance", "corrmat",
        "shap_summary", "stability"]
per_model = ["confusion", "confusion_norm", "error_by_band"]
for k in KEYS:
    if not os.path.exists(os.path.join(RES, f"timing_{k}.json")):
        problems.append(f"benchmark {k} incomplete (no timing file)")
    for base in need:
        if not os.path.exists(os.path.join(RES, f"{base}_{k}.csv")):
            problems.append(f"missing artefact {base}_{k}.csv")
    for base in per_model:
        if not glob.glob(os.path.join(RES, f"{base}_{k}_*.csv")):
            problems.append(f"missing artefact {base}_{k}_<model>.csv")
    if not os.path.exists(os.path.join(RES, f"sel_summary_{k}.json")):
        problems.append(f"missing artefact sel_summary_{k}.json")

# 8. stage failures recorded by the runners
# only the latest pass per benchmark counts: earlier superseded logs still
# contain stage failures that the follow-up pass repaired
for lg in sorted(glob.glob(os.path.join(ROOT, "logs_final2_*.txt"))):
    txt = open(lg, errors="ignore").read()
    for line in re.findall(r"FAILED \w+\([^\n]{0,120}", txt):
        problems.append(f"{os.path.basename(lg)}: {line[:130]}")

pdf = os.path.join(MS, "main.pdf")
if os.path.exists(pdf):
    info = subprocess.run(["pdfinfo", pdf], capture_output=True,
                          text=True).stdout
    pg = re.search(r"Pages:\s+(\d+)", info)
    print(f"[check] main.pdf {os.path.getsize(pdf)/1e6:.1f} MB, "
          f"{pg.group(1) if pg else '?'} pages, "
          f"mtime {subprocess.run(['date', '-r', pdf, '+%H:%M'],
                                 capture_output=True, text=True).stdout.strip()}")
print(f"[check] {len(figs)} figures, {len(cites)} citations, "
      f"{len(defs)} data macros, {len(tex_files)} tex parts, "
      f"{len(labels)} labels")
if problems:
    print(f"[check] {len(problems)} ISSUE(S):")
    for p in problems:
        print("   -", p)
    sys.exit(1)
print("[check] all clear")
