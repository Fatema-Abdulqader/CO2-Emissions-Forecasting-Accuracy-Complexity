#!/usr/bin/env python3
"""Flag text-mode characters that break LaTeX in the generated floats.

Two characters are responsible for every fatal error this project has hit in a
generated table: a `_` that reached text mode (``Missing $ inserted``) and a
mis-counted `&` (``Extra alignment tab``). The latter is covered by
``lint_tables.py``; this script covers the former plus an unbalanced `$`.

Usage: python3 lint_tex.py [dir]      exit 0 = clean
"""
import glob
import os
import re
import sys


def strip_safe(txt):
    """Remove constructs in which _, % and $ are legal."""
    txt = re.sub(r"\\texttt\{[^{}]*\}", "", txt)
    txt = re.sub(r"\\verb\|[^|]*\|", "", txt)
    txt = re.sub(r"\$[^$]*\$", "", txt)          # inline maths
    txt = re.sub(r"\\label\{[^}]*\}", "", txt)
    txt = re.sub(r"\\ref\{[^}]*\}|\\eqref\{[^}]*\}|\\cite\{[^}]*\}", "", txt)
    txt = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", "", txt)
    txt = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}", "", txt)
    txt = re.sub(r"\\[a-zA-Z]+\*?", lambda m: " " * len(m.group(0)), txt)
    txt = txt.replace("\\_", "")
    return txt


def scan(path):
    bad = []
    raw = open(path, errors="ignore").read()
    for n, line in enumerate(raw.split("\n"), 1):
        if line.startswith("%"):
            continue
        probe = strip_safe(line)
        if "_" in probe:
            bad.append(f"{os.path.basename(path)}:{n} bare underscore: "
                       + line.strip()[:100])
        if probe.count("$") % 2:
            bad.append(f"{os.path.basename(path)}:{n} unbalanced $: "
                       + line.strip()[:100])
    return bad


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/ubuntu/co2_eml/manuscript/tables"
    files = sorted(glob.glob(os.path.join(d, "*.tex")))
    bad = []
    for f in files:
        bad += scan(f)
    if bad:
        print(f"[lint] {len(bad)} text-mode hazard(s):")
        for b in bad[:25]:
            print("   -", b)
        sys.exit(1)
    print(f"[lint] {len(files)} float files: no bare underscores or "
          f"unbalanced maths")


if __name__ == "__main__":
    main()
