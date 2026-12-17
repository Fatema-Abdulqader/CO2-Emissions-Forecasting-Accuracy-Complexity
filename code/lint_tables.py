#!/usr/bin/env python3
"""Static validation of the generated LaTeX tables.

One mis-counted ``&`` in an auto-generated table aborts the whole PDF with
``Extra alignment tab has been changed to \\cr`` or silently drops cells, and
LaTeX only reports it after a multi-minute compile of the full manuscript - and
even then names the line of the *closing* tag rather than the offending row.
This linter reconstructs the column count from each environment preamble and
checks the span-adjusted cell count of every row, so a generator bug costs
milliseconds instead of a build cycle.

Usage:  python3 lint_tables.py [directory-holding-tab_*.tex]
Exit 0 when every table is internally consistent.
"""
import glob
import os
import re
import sys

BEGIN_RE = re.compile(r"\\begin\{(tabular|tabularx|array|longtable)\}")
SPAN_RE = re.compile(r"\\multicolumn\{(\d+)\}")
ROW_END = "\\\\"


def _braced(s, i):
    """Return (content, index_after) for the balanced {...} starting at i."""
    while i < len(s) and s[i] in " \n\t":
        i += 1
    if i >= len(s) or s[i] != "{":
        return None, i
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    return None, i


def _optional(s, i):
    """Skip a balanced [...] argument if one is present."""
    while i < len(s) and s[i] in " \n\t":
        i += 1
    if i < len(s) and s[i] == "[":
        depth, j = 0, i
        while j < len(s):
            if s[j] == "[":
                depth += 1
            elif s[j] == "]":
                depth -= 1
                if depth == 0:
                    return j + 1
            j += 1
    return i


SPEC_CHARS = set("lcrXpmb@!|*<>{} \t\n")


def preambles(txt):
    """Yield (env, colspec, body) for every tabular-like environment.

    ``tabular`` is followed by the column specification alone, while
    ``tabularx``/``array``/``longtable`` take a width argument first. Rather
    than branching per environment, the first braced group is read and
    classified: a specification contains only alignment characters, a width
    contains a command or a dimension.
    """
    for m in BEGIN_RE.finditer(txt):
        env = m.group(1)
        i = _optional(txt, m.end())
        a, i = _braced(txt, i)
        if a is None:
            continue
        probe = re.sub(r"[<>]\{[^}]*\}", "", a)   # decorations are not widths
        if all(ch in SPEC_CHARS for ch in probe):
            spec = a
        else:                                   # a width: spec comes next
            i = _optional(txt, i)
            spec, i = _braced(txt, i)
            if spec is None:
                continue
        end = txt.find("\\end{" + env, i)
        if end < 0:
            continue
        yield env, spec, txt[i:end]


def ncols(colspec):
    """Columns declared by a tabular preamble."""
    s = colspec
    for _ in range(8):                          # expand *2{lr} repeats
        m = re.search(r"\*(\d+)\{([^{}]*)\}", s)
        if not m:
            break
        s = s[:m.start()] + m.group(2) * int(m.group(1)) + s[m.end():]
    s = re.sub(r"[@!]\{[^}]*\}", "", s)         # @{} / !{} padding
    s = re.sub(r"([pbm])\s*\{[^}]*\}", r"\1", s)  # p{3cm} keeps one column
    s = re.sub(r"[<>]\{[^}]*\}", "", s)         # >{\bfseries} decorations
    s = s.replace("|", "")
    return len(re.findall(r"[lcrXpbm]", s))


def span_of(row):
    """Cells in a row, counting \\multicolumn{n} as n columns."""
    body = row
    spans = [int(n) for n in SPAN_RE.findall(body)]
    for n in spans:                             # hide spanning groups
        body = SPAN_RE.sub("", body, 1)
        body = body.replace("{" + str(n) + "}", "", 1)
    body = re.sub(r"\\(?:addlinespace|midrule|toprule|bottomrule|cmidrule)"
                  r"(?:\([^)]*\))?(?:\{[^}]*\})?", "", body)
    return len(body.split("&")) - len(spans) + sum(spans)


def lint(path):
    txt = open(path, errors="ignore").read()
    bad = []
    for env, spec, body in preambles(txt):
        want = ncols(spec)
        if want < 1:
            bad.append(f"{os.path.basename(path)}: unreadable preamble "
                       f"'{spec}'")
            continue
        # join continuation lines so a row split over source lines is one row
        flat = " ".join(l for l in body.split("\n") if l.strip())
        chunk, pos = "", 0
        rows = []
        while True:
            k = flat.find(ROW_END, pos)
            if k < 0:
                break
            rows.append(flat[pos:k].strip())
            pos = k + len(ROW_END)
        for r in rows:
            if "&" not in r and "multicolumn" not in r and r:
                continue                        # rules and single-cell lines
            if not r:
                continue
            got = span_of(r)
            if got != want:
                bad.append(f"{os.path.basename(path)} [{env} '{spec}' = "
                           f"{want} cols]: row has {got} -> " + r[:88])
    return bad


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else \
        "/home/ubuntu/co2_eml/manuscript/tables"
    files = sorted(glob.glob(os.path.join(d, "tab_*.tex")))
    bad = []
    for f in files:
        bad += lint(f)
    if bad:
        print(f"[lint] {len(bad)} COLUMN MISMATCH(ES) across {len(files)} "
              f"tables ({len(set(b.split(':')[0] for b in bad))} files):")
        for b in bad[:40]:
            print("   -", b)
        sys.exit(1)
    print(f"[lint] {len(files)} generated tables: column counts consistent")


if __name__ == "__main__":
    main()
