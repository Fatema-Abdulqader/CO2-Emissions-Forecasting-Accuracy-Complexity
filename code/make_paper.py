#!/usr/bin/env python3
"""Assemble the paper artefacts: figures, tables, macros, code listing, PDF."""
import json, os, re, subprocess, sys, time

ROOT = "/home/ubuntu/co2_eml"
CODE = os.path.join(ROOT, "code")
MS = os.path.join(ROOT, "manuscript")
sys.path.insert(0, CODE)

KEYS = ["D1_CCPP", "D2_GT", "D3_IND", "D4_PLANT"]


def wait_for_runs(max_minutes=200):
    """Block until every benchmark wrote its timing_*.json (or timeout)."""
    t0 = time.time()
    while time.time() - t0 < max_minutes * 60:
        done = [k for k in KEYS
                if os.path.exists(os.path.join(ROOT, "results", f"timing_{k}.json"))]
        if len(done) == len(KEYS):
            print("[wait] all benchmarks complete:", done, flush=True)
            return True
        print(f"[wait] {len(done)}/{len(KEYS)} complete "
              f"({', '.join(done) or 'none'})", flush=True)
        time.sleep(60)
    print("[wait] timeout; proceeding with available results", flush=True)
    return False


def code_listing(path="manuscript/code_listing.tex"):
    """Extract the framework core verbatim from the executed sources."""
    spec = [
        ("co2ml/features.py", ["def build_frame", "def _forecast_frame",
                               "def expand_pool", "def prechain_splits",
                               "def holdout_split"]),
        ("co2ml/selection.py", ["def stage1_filter", "def stage2_wrapper",
                                "def stage3_embedded", "def rank_fuse",
                                "def variant_columns"]),
        ("co2ml/models.py", ["def get_model", "def search_space",
                             "class CnnLstm"]),
        ("co2ml/metrics.py", ["def rmse", "def r2", "def smape",
                             "def band_accuracy", "def wilcoxon_vs_best"]),
        ("co2ml/explain.py", ["def shap_matrix", "def pdp_grid",
                              "def band_of"]),
        ("co2ml/analysis.py", ["def residual_report", "def qq_points",
                               "def durbin_watson", "def heteroscedasticity",
                               "def conformal_interval"]),
        ("run_experiment.py", ["def tune", "def evaluate", "def stage_selection",
                               "def stage_sota", "def stage_diagnostics",
                               "def stage_xai", "def stage_ablation_hp"]),
    ]

    def grab(text, needle):
        lines = text.split("\n")
        start = None
        for i, ln in enumerate(lines):
            if ln.startswith(needle) or ln.startswith(needle.replace("def ", "def ")):
                start = i
                break
            if needle in ln and (ln.strip().startswith("def ") or
                                 ln.strip().startswith("class ")):
                start = i
                break
        if start is None:
            return None
        # decorators / preceding comment block
        j = start
        while j > 0 and (lines[j - 1].strip().startswith("@") or
                         lines[j - 1].strip().startswith("#")):
            j -= 1
        out = [lines[j]] if j != start else []
        j = start
        while j < len(lines):
            ln = lines[j]
            if j > start and ln and not ln[0].isspace() and \
                    not ln.startswith((")", "]", "}")):
                break
            out.append(ln)
            j += 1
        while out and not out[-1].strip():
            out.pop()
        return "\n".join(out)

    chunks, total = [], 0
    for fn, needles in spec:
        text = open(os.path.join(CODE, fn)).read()
        for n in needles:
            c = grab(text, n)
            if not c:
                continue
            if len(c) > 5200:
                c = c[:c.rindex("\n", 0, 5200)] + "\n    # ... (listing "
                "truncated for length)"
            total += c.count("\n") + 1
            chunks.append((fn, n, c))
    with open(os.path.join(ROOT, path), "w") as fh:
        fh.write("% AUTO-GENERATED verbatim extract of the executed pipeline\n")
        for i, (fn, n, c) in enumerate(chunks):
            head = n.split("(")[0].replace("def ", "").replace("class ", "")
            safe = fn.replace("_", "\\textunderscore{}")
            head = head.replace("_", "\\textunderscore{}")
            fh.write(f"\\subsubsection*{{\\texttt{{{safe}}}"
                     f"\\textasciitilde\\texttt{{{head}}}}}\n")
            fh.write("\\begin{lstlisting}[style=py]\n")
            fh.write(c)
            fh.write("\n\\end{lstlisting}\n")
            if i < len(chunks) - 1:
                fh.write("\\vspace{2pt}\n")
    print(f"[listing] {len(chunks)} blocks, {total} lines -> {path}")


def stub_figures():
    """Placeholder PDFs for figures whose artefacts are not ready yet."""
    import glob as _g
    import re as _re
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fdir = os.path.join(ROOT, "figures")
    os.makedirs(fdir, exist_ok=True)
    names = set()
    for f in _g.glob(os.path.join(MS, "*.tex")):
        names |= set(_re.findall(r"\\includegraphics(?:\[[^\]]*\])?"
                                 r"\{([^}]+)\}", open(f).read()))
    made = []
    for n in sorted(names):
        if "/" in n or n.endswith((".png", ".pdf")):
            continue
        if os.path.exists(os.path.join(fdir, n + ".pdf")):
            continue
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.axis("off")
        ax.text(0.5, 0.55, n.replace("_", " "), ha="center", va="center",
                fontsize=11, color="#7a8798")
        ax.text(0.5, 0.38, "figure pending run completion", ha="center",
                va="center", fontsize=8, color="#aab4c0")
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor("#c9d1da")
        ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(os.path.join(fdir, n + ".pdf"), bbox_inches="tight")
        plt.close(fig)
        made.append(n)
    if made:
        print(f"[figures] stubbed {len(made)} pending figures")
    return made


def build_latex(rerun=4):
    env = dict(os.environ, TEXMFHOME="/home/ubuntu/texmf")
    for i in range(rerun):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode",
                            "-halt-on-error", "main.tex"], cwd=MS,
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            open(os.path.join(MS, "latex_error.log"), "w").write(
                r.stdout + "\n" + r.stderr)
            print(f"[latex] pass {i+1} FAILED -> latex_error.log", flush=True)
            return False
        print(f"[latex] pass {i+1} ok", flush=True)
    b = subprocess.run(["bibtex", "main"], cwd=MS, capture_output=True,
                       text=True, env=env)
    print("[bibtex]", b.returncode, (b.stdout or "")[-600:], flush=True)
    for i in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode",
                            "-halt-on-error", "main.tex"], cwd=MS,
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            open(os.path.join(MS, "latex_error.log"), "w").write(r.stdout)
            print(f"[latex] post-bibtex pass {i+1} FAILED", flush=True)
            return False
        print(f"[latex] post pass {i+1} ok", flush=True)
    return True


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("wait", "all"):
        wait_for_runs()
    if step in ("artefacts", "all"):
        from co2ml import plotting, tables, numbers, manifest
        plotting.make_all(ROOT, KEYS, include_raw=True)
        tables.make_all(ROOT, KEYS)
        numbers.build(ROOT, KEYS)
        manifest.emit(ROOT)
        code_listing()
    if step in ("latex", "all"):
        # a mis-counted alignment tab in a generated table aborts the whole
        # document, so validate the floats before spending a compile on them
        import subprocess
        for _lint in ("lint_tables.py", "lint_tex.py"):
            _r = subprocess.run([sys.executable, _lint],
                                cwd=os.path.dirname(os.path.abspath(__file__)),
                                capture_output=True, text=True)
            if _r.returncode != 0:
                print(_r.stdout)
                print(f"[{_lint}] refusing to compile inconsistent floats")
                sys.exit(1)
        rc = subprocess.run([sys.executable, "lint_tables.py"],
                            cwd=os.path.dirname(os.path.abspath(__file__)),
                            capture_output=True, text=True)
        print(rc.stdout.strip().splitlines()[-1] if rc.stdout.strip() else
              "[lint] no output")
        if rc.returncode != 0:
            print(rc.stdout)
            print("[lint] refusing to compile inconsistent tables")
            sys.exit(1)
        stub_figures()
        ok = build_latex()
        pdf = os.path.join(MS, "main.pdf")
        if ok and os.path.exists(pdf):
            size = os.path.getsize(pdf) / 1e6
            print(f"[done] PDF {size:.1f} MB at {pdf}", flush=True)
