"""Center the header cells of numeric columns in generated tables (owner 2026-11-11: column titles sat right- or
left-aligned over their numbers, "especially in the appendix").

Run after the table generators: python3 scripts/center_table_headers.py tables/*.tex
The rewrite is idempotent. A single-column header cell over a numeric column becomes \\multicolumn{1}{c}{...};
a numeric column without intervals whose header is wider than its numbers is centered as a whole (its l or r
becomes c), so that header and numbers share a centre; header cells over text columns, cells that already
span columns, the first column (row labels) and every body row are left as they are. A column is numeric when most of its body cells start with
a number, a sign or a dash. The edge columns keep their @{} padding.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

NUMERIC = re.compile(r"^\s*(?:\$?\s*(?:[+\-]|\\pm|\\approx|\\leq|<|>)?\s*\$?\s*\d|\$?-?\$?\s*\d|--|\$-\$|\$\+\$|\$\\pm|\\checkmark|\\textcolor\{[^}]*\}\{\s*\$?[+\-\d])")


def split_spec(spec: str) -> list[dict]:
    """Columns of a tabular preamble, each with its alignment and whether @{} sits before / after it."""
    cols, i, pending_at = [], 0, False
    while i < len(spec):
        ch = spec[i]
        if ch == "@" or ch == "!":
            j = match_brace(spec, i + 1)
            if cols and not pending_at and i > 0 and spec[i - 1] not in "|":
                cols[-1]["at_after"] = spec[i:j + 1]
            else:
                pending_at = spec[i:j + 1]
            i = j + 1
            continue
        if ch in "lrc":
            cols.append({"align": ch, "at_before": pending_at or "", "at_after": ""})
            pending_at = False
        elif ch in "pmbX":
            j = match_brace(spec, i + 1)
            cols.append({"align": "p", "at_before": pending_at or "", "at_after": ""})
            pending_at = False
            i = j
        elif ch in "SD":
            cols.append({"align": "S", "at_before": pending_at or "", "at_after": ""})
            pending_at = False
            if i + 1 < len(spec) and spec[i + 1] == "[":
                i = spec.index("]", i)
        elif ch == "*":
            j = match_brace(spec, i + 1)
            n = int(spec[i + 2:j])
            k = match_brace(spec, j + 1)
            inner = split_spec(spec[j + 2:k])
            cols.extend([dict(c) for _ in range(n) for c in inner])
            i = k
        i += 1
    return cols


def rewrite_spec(spec: str, centered: list[int]) -> str:
    """Change the alignment letter of the given columns to c (only plain l or r letters)."""
    if not centered:
        return spec
    out, i, col = [], 0, -1
    while i < len(spec):
        ch = spec[i]
        if ch in "@!":
            j = match_brace(spec, i + 1); out.append(spec[i:j + 1]); i = j + 1; continue
        if ch in "pmbX":
            j = match_brace(spec, i + 1); col += 1; out.append(spec[i:j + 1]); i = j + 1; continue
        if ch in "lrcSD":
            col += 1
            out.append("c" if col in centered and ch in "lr" else ch)
            i += 1; continue
        out.append(ch); i += 1
    return "".join(out)


def match_brace(s: str, i: int) -> int:
    assert s[i] == "{", (s, i)
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    raise ValueError(s)


def split_cells(row: str) -> list[str]:
    cells, depth, buf = [], 0, ""
    for k, ch in enumerate(row):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "&" and depth == 0 and (k == 0 or row[k - 1] != "\\"):
            cells.append(buf)
            buf = ""
        else:
            buf += ch
    cells.append(buf)
    return cells


def visible_len(cell: str) -> int:
    """Rough printed width of a cell in characters: commands, braces and math markers removed."""
    s = re.sub(r"\\(?:footnotesize|small|scriptsize|textit|textbf|emph|mathrm|text|,|;|!|hspace\{[^}]*\})", "", cell)
    s = re.sub(r"\\[a-zA-Z]+", "x", s)
    return len(re.sub(r"[{}$\s]", "", s))


def span_of(cell: str) -> int:
    m = re.match(r"\s*\\multicolumn\{(\d+)\}", cell)
    return int(m.group(1)) if m else 1


def process(text: str) -> str:
    out, pos = [], 0
    for m in re.finditer(r"\\begin\{tabular\*?\}(?:\{[^{}]*\})?\{", text):
        start = m.end() - 1
        spec_end = match_brace(text, start)
        spec = text[start + 1:spec_end]
        end = text.find("\\end{tabular", spec_end)
        body = text[spec_end + 1:end]
        if "\\toprule" not in body or "\\midrule" not in body:
            continue
        cols = split_spec(spec)
        head_s = body.index("\\toprule") + len("\\toprule")
        head_e = body.index("\\midrule")
        header, rest = body[head_s:head_e], body[head_e:]
        bottom = rest.find("\\bottomrule")
        rows = [r for r in re.split(r"\\\\", rest[len("\\midrule"):bottom if bottom > 0 else None]) if "&" in r]
        numeric = [0] * len(cols)
        total = [0] * len(cols)
        body_w = [0] * len(cols)
        has_interval = [False] * len(cols)
        for r in rows:
            r = re.sub(r"\\(?:mid|cmid|bottom|top)rule(?:\([^)]*\))?(?:\{[^}]*\})?|\\addlinespace(?:\[[^]]*\])?", "", r)
            if "&" not in r:
                continue
            j = 0
            for c in split_cells(r):
                if j >= len(cols):
                    break
                if span_of(c) == 1 and c.strip():
                    total[j] += 1
                    numeric[j] += bool(NUMERIC.match(c.strip()))
                    body_w[j] = max(body_w[j], visible_len(c))
                    has_interval[j] |= '[' in c
                j += span_of(c)
        is_num = [t > 0 and n / t >= 0.6 for n, t in zip(numeric, total)]
        head_w = [0] * len(cols)
        for line in header.split("\\\\"):
            if "&" not in line:
                continue
            j = 0
            for c in split_cells(re.sub(r"^\s*(?:\\(?:cmidrule|cline)(?:\([^)]*\))?\{[^}]*\}\s*)*", "", line)):
                if span_of(c) == 1 and j < len(cols):
                    head_w[j] = max(head_w[j], visible_len(re.sub(r"^\s*\\multicolumn\{1\}\{[^}]*\}", "", c)))
                j += span_of(c)
        # a short numeric column under a wider header is centered as a whole; others keep their alignment
        center_body = [0 < j and is_num[j] and not has_interval[j] and cols[j]["align"] in "lr"
                       and head_w[j] > body_w[j] + 2 for j in range(len(cols))]
        new_lines = []
        for line in header.split("\\\\"):
            if "&" not in line or not line.strip():
                new_lines.append(line)
                continue
            lead = re.match(r"^(\s*(?:\\(?:cmidrule|cline)(?:\([^)]*\))?\{[^}]*\}\s*)*)", line).group(1)
            cells = split_cells(line[len(lead):])
            j, new_cells = 0, []
            for c in cells:
                s = span_of(c)
                stripped = c.strip()
                if (s == 1 and stripped and not stripped.startswith("\\multicolumn") and 0 < j < len(cols) and is_num[j] and not center_body[j]
                        and cols[j]["align"] in "lrS"):
                    col = cols[j]
                    pre = col["at_before"] if col["at_before"] else ""
                    post = col["at_after"] if col["at_after"] else ""
                    lw, rw = re.match(r"^\s*", c).group(0), re.search(r"\s*$", c).group(0)
                    c = f"{lw}\\multicolumn{{1}}{{{pre}c{post}}}{{{stripped}}}{rw}"
                new_cells.append(c)
                j += s
            new_lines.append(lead + "&".join(new_cells))
        new_header = "\\\\".join(new_lines)
        new_spec = rewrite_spec(spec, [j for j in range(len(cols)) if center_body[j]])
        out.append(text[pos:start + 1])
        out.append(new_spec)
        out.append(text[spec_end:spec_end + 1 + head_s])
        out.append(new_header)
        pos = spec_end + 1 + head_e
    out.append(text[pos:])
    return "".join(out)


def main() -> int:
    changed = 0
    for p in map(Path, sys.argv[1:]):
        t = p.read_text()
        n = process(t)
        if n != t:
            p.write_text(n)
            changed += 1
            print("centered headers:", p)
    print(changed, "file(s) changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
