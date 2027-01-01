"""Detect numbers typed by hand in LaTeX thesis chapters and their \\input files.

Key features:
  - Fast token-jumping LaTeX masker (skips comments, ``\\tn``/``\\tnen``,
    labels/refs/cites, file paths, lengths, column specs, inline listings,
    TikZ/pgfplots geometry while keeping ``\\node{...}`` text,
    ``\\Phasezerotable``/``\\Phaseonetable`` path+label args, pure index
    subscripts like ``x_1``/``D_{1,0}``, symbol exponents like
    ``\\sigma^2``/``x^2``, and ``Elaborado pelo autor, 20xx`` years).
  - Keeps numeric-base exponents such as ``10^{-3}`` and ``2^{15}``.
  - Follows ``\\input{...}`` recursively from the content chapters, skipping
    generated files whose first line contains ``GENERATED``.
  - Two-pass allow-list matching: exact context first, then fuzzy match
    (``difflib.SequenceMatcher`` >= ``FUZZY_THRESHOLD``) among remaining
    entries of the same ``(chapter, number)``.
  - CLI ``--refresh`` updates contexts matched in pass 2 and drops stale rows;
    it NEVER adds new rows.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import difflib
import pathlib
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass

ALLOWED_REASONS: frozenset[str] = frozenset({
    "citation",
    "name",
    "math",
    "unit/format",
    "example_input",
    "pending",
})

CONTENT_CHAPTERS: tuple[str, ...] = (
    "04-abstract.tex",
    "06-Introduction.tex",
    "07-bibliographicRevision.tex",
    "08-proposedApproach.tex",
    "09-testsAndResults.tex",
    "10-conclusions.tex",
    "11-appendices.tex",
)

FUZZY_THRESHOLD: float = 0.60

# Environments whose entire body is skipped inside chapter prose.
_SKIP_ENVS = frozenset({
    "lstlisting",
    "verbatim",
    "Verbatim",
    "minted",
    "filecontents",
    "filecontents*",
    "comment",
    "dirtree",
})

_TIKZ_ENVS = frozenset({
    "tikzpicture",
    "axis",
    "semilogyaxis",
    "loglogaxis",
    "semilogxaxis",
})

_SKIP_CMDS = frozenset({
    "tn", "tnen",
    "autoref", "ref", "eqref", "pageref", "label", "nameref", "cref", "Cref",
    "cite", "citeonline", "citet", "citep", "citeyear", "citeauthor", "nocite",
    "includegraphics", "input", "include", "lstinputlisting", "bibliography",
    "bibliographystyle", "url", "csvreader", "csvcol",
    "vspace", "hspace", "setlength", "addtolength", "definecolor", "color",
    "rowcolor", "cellcolor", "fontsize", "linespread", "selectfont",
    "ac", "acs", "acl", "acf", "acp", "acsp", "aclp", "acfp", "acused",
    "acresetall", "acro",
    "cmidrule", "cline", "toprule", "midrule", "bottomrule",
    "renewcommand", "newcommand", "providecommand", "DeclareMathOperator",
    "usetikzlibrary", "pgfplotsset", "tikzset", "lstset", "hypersetup",
    "captionsetup", "geometry", "pagestyle", "thispagestyle",
    "addplot", "addplot3", "addlegendentry",
    "phantom", "hphantom", "vphantom",
    "scalebox", "rotatebox", "dirtree",
})

_KEEP_LAST_ARG_CMDS: dict[str, int] = {
    "href": 1,
    "hyperref": 0,
    "textcolor": 1,
    "colorbox": 1,
    "fcolorbox": 2,
    "multicolumn": 2,
    "multirow": 2,
    "resizebox": 2,
    "parbox": 1,
    "raisebox": 1,
    "dec": 0,
}

_SKIP_BEGIN_ARGS: dict[str, int] = {
    "tabular": 1,
    "tabular*": 2,
    "tabularx": 2,
    "longtable": 1,
    "array": 1,
    "minipage": 1,
    "multicols": 1,
    "adjustbox": 1,
    "axis": 0,
    "semilogyaxis": 0,
    "loglogaxis": 0,
    "semilogxaxis": 0,
}

_SINGLE_ARG_CMDS = frozenset({
    "tn", "tnen", "label", "ref", "autoref", "eqref", "pageref", "nameref",
    "cite", "citeonline", "citet", "citep", "citeyear", "citeauthor", "nocite",
    "includegraphics", "input", "include", "lstinputlisting", "url",
    "ac", "acs", "acl", "acf", "acp", "acsp", "aclp", "acfp",
    "cmidrule", "cline", "color", "rowcolor", "cellcolor", "vspace", "hspace", "dirtree",
})

_CMD_RE = re.compile(r"\\([A-Za-z]+\*?)")
_TOKEN_RE = re.compile(r"[\\_(^]")
_CITE_RE = re.compile(r"\\(?:cite|citeonline|citet|citep|citeyear|citeauthor)\s*(?:\[[^\]]*\])?\s*\{[^}]+\}")
_INPUT_RE = re.compile(r"\\input\s*\{([^}]+)\}")
# The unit touches the number: with a space, "213 em cada base" would be a length ("em") and a typed result would pass in silence.
_LENGTH_RE = re.compile(
    r"(?<![\d,.}])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:(?:pt|cm|mm|em|ex|bp|sp|in|pc|dd|cc|mu)\b"
    r"|\\(?:linewidth|textwidth|columnsep|baselineskip|paperwidth|paperheight)\b)"
)
_LEGEND_YEAR_RE = re.compile(r"Elaborado pelo autor,\s*\d{4}(?:\s*\([^)]*\))?")
_NAME_PHRASE_RE = re.compile(
    r"(?:Quest[ãa]o|Fase|Categorias?|parte)\s*[~ ]?\d+(?:\s*(?:e|de)\s*[~ ]?\d+)?\b"
)
_STEP_LABEL_RE = re.compile(r"(?<![\w.,])\d{1,2}[a-z]?\.\s+(?=[A-Za-zÀ-ÿ\\:])")
_NUM_RE = re.compile(r"(?<![A-Za-z\\])(\d+(?:(?:\{,\}|[.,])\d+)?)")
_FILE_LIKE_RE = re.compile(r"\.(?:tex|py|cpp|hpp|c|h|csv|tsv|json|toml|pdf|png|jpg|jpeg|svg|md|sh|sqlite|npz|mat)\b")
_POW_RE = re.compile(r"(\d+(?:(?:\{,\}|[.,])\d+)?)\s*\^\s*(?:\{\s*([-+]?\d+(?:[.,]\d+)?)\s*\}|([-+]?\d))")
_INDEX_INNER_RE = re.compile(r"[\w,\s+\-\\]+")
_COORD_INNER_RE = re.compile(r"[\s0-9.,+\-:*/]+")
_SYM_EXP_RE = re.compile(r"\{\s*[-+]?[\w,]+\s*\}|[-+]?\w")
_ENV_BOUND_RE = re.compile(r"\\(begin|end)\{(?:table|table\*|figure|figure\*|longtable)\}")


@dataclass(frozen=True)
class TypedNumber:
    chapter: str
    line: int
    number: str
    context: str
    sentence: str
    has_citation: bool


def _strip_comments(text: str) -> str:
    """Replace unescaped %... comments with spaces, preserving exact lengths and line breaks."""
    out = []
    for line in text.splitlines(keepends=True):
        eol = "\n" if line.endswith("\n") else ""
        body_len = len(line) - len(eol)
        cut = body_len
        i = 0
        while i < body_len:
            ch = line[i]
            if ch == "\\":
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        if cut >= body_len:
            out.append(line)
        else:
            out.append(line[:cut] + (" " * (body_len - cut)) + eol)
    return "".join(out)


def _blank_span(buf: list[str], start: int, end: int) -> None:
    if end > len(buf):
        end = len(buf)
    for i in range(start, end):
        if buf[i] != "\n":
            buf[i] = " "


def _match_delim(text: str, pos: int, open_ch: str, close_ch: str) -> int:
    if pos >= len(text) or text[pos] != open_ch:
        return -1
    depth = 0
    i = pos
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t":
        pos += 1
    return pos


def _skip_opt_args(text: str, pos: int) -> int:
    while True:
        p = _skip_ws(text, pos)
        if p < len(text) and text[p] == "[":
            end = _match_delim(text, p, "[", "]")
            if end == -1:
                return pos
            pos = end
        else:
            return pos


def _is_symbol_base(text: str, caret_pos: int) -> bool:
    """True when the token immediately before ``^`` is a symbol (not a digit)."""
    j = caret_pos - 1
    while j >= 0 and text[j] in " \t":
        j -= 1
    if j < 0:
        return False
    ch = text[j]
    if ch.isdigit():
        return False
    if ch.isalpha():
        return True
    if ch == "}":
        # Walk back to opening '{' and check if it's a numeric base like {10}^{2}
        depth = 0
        k = j
        while k >= 0:
            if text[k] == "}":
                depth += 1
            elif text[k] == "{":
                depth -= 1
                if depth == 0:
                    inner = text[k + 1:j].strip()
                    return not bool(re.fullmatch(r"\d+(?:[.,]\d+)?", inner))
            k -= 1
        return True
    if ch == ")":
        return False
    return False


def _mask_latex(raw: str, is_listing_file: bool = False) -> str:
    """Blank out non-prose LaTeX constructs while preserving exact offsets."""
    if is_listing_file:
        # For included standalone listings/* files, keep comments and code values!
        # Blank the \begin{lstlisting}[...]/\end{lstlisting} header/footer, except the caption, which is prose, and the
        # LaTeX between (*@ and @*): a generated number, whose key may have digits ("p00.n.wavelets").
        text = raw
        buf = list(text)
        m_b = re.match(r"\\begin\s*\{lstlisting\}", text)
        if m_b:
            p = _skip_opt_args(text, m_b.end())
            _blank_span(buf, 0, p)
            m_c = re.search(r"caption\s*=\s*(?=\{)", text[:p])
            if m_c:
                end = _match_delim(text, m_c.end(), "{", "}")
                buf[m_c.end():end] = _mask_latex(text[m_c.end():end])
        for m in re.finditer(r"\(\*@.*?@\*\)", text):
            _blank_span(buf, m.start(), m.end())
        m_e = re.search(r"\\end\s*\{lstlisting\}", text)
        if m_e:
            _blank_span(buf, m_e.start(), m_e.end())
        return "".join(buf)

    text = _strip_comments(raw)
    buf = list(text)
    n = len(text)
    env_stack: list[str] = []
    tikz_depth = 0
    pos = 0

    while pos < n:
        m_tok = _TOKEN_RE.search(text, pos)
        if not m_tok:
            break
        i = m_tok.start()
        ch = m_tok.group(0)

        if ch == "\\":
            m_cmd = _CMD_RE.match(text, i)
            if m_cmd:
                cmd = m_cmd.group(1)
                cmd_end = m_cmd.end()

                if cmd == "begin":
                    p = _skip_ws(text, cmd_end)
                    if p < n and text[p] == "{":
                        e_end = _match_delim(text, p, "{", "}")
                        if e_end != -1:
                            env = text[p + 1:e_end - 1].strip()
                            if env in _SKIP_ENVS:
                                close_m = re.compile(r"\\end\s*\{" + re.escape(env) + r"\}").search(text, e_end)
                                end_skip = close_m.end() if close_m else n
                                _blank_span(buf, i, end_skip)
                                pos = end_skip
                                continue
                            env_stack.append(env)
                            if env in _TIKZ_ENVS:
                                tikz_depth += 1
                            p2 = _skip_opt_args(text, e_end)
                            for _ in range(_SKIP_BEGIN_ARGS.get(env, 0)):
                                p3 = _skip_ws(text, p2)
                                if p3 < n and text[p3] == "{":
                                    b_end = _match_delim(text, p3, "{", "}")
                                    if b_end == -1:
                                        break
                                    p2 = b_end
                            _blank_span(buf, i, p2)
                            pos = p2
                            continue

                if cmd == "end":
                    p = _skip_ws(text, cmd_end)
                    if p < n and text[p] == "{":
                        e_end = _match_delim(text, p, "{", "}")
                        if e_end != -1:
                            env = text[p + 1:e_end - 1].strip()
                            if env_stack and env_stack[-1] == env:
                                popped = env_stack.pop()
                                if popped in _TIKZ_ENVS and tikz_depth > 0:
                                    tikz_depth -= 1
                            elif env in env_stack:
                                while env_stack:
                                    popped = env_stack.pop()
                                    if popped in _TIKZ_ENVS and tikz_depth > 0:
                                        tikz_depth -= 1
                                    if popped == env:
                                        break
                            _blank_span(buf, i, e_end)
                            pos = e_end
                            continue

                if tikz_depth > 0 and cmd in ("node", "label"):
                    p = _skip_ws(text, cmd_end)
                    while p < n:
                        p = _skip_ws(text, p)
                        if p < n and text[p] == "[":
                            end = _match_delim(text, p, "[", "]")
                            if end == -1:
                                break
                            p = end
                        elif p < n and text[p] == "(":
                            end = _match_delim(text, p, "(", ")")
                            if end == -1:
                                break
                            p = end
                        elif text.startswith("at", p) and (p + 2 >= n or not text[p + 2].isalpha()):
                            p += 2
                        else:
                            break
                    _blank_span(buf, i, p)
                    pos = p
                    continue

                if tikz_depth > 0 and cmd in ("draw", "fill", "filldraw", "path", "clip", "coordinate", "shade", "matrix", "addplot", "addplot3"):
                    p = cmd_end
                    while p < n and text[p] != ";":
                        if text.startswith("\\node", p):
                            break
                        if text[p] == "{":
                            b_end = _match_delim(text, p, "{", "}")
                            if b_end == -1:
                                break
                            p = b_end
                            continue
                        p += 1
                    if p < n and text[p] == ";":
                        p += 1
                    _blank_span(buf, i, p)
                    pos = p
                    continue

                if tikz_depth > 0 and cmd == "def":
                    p = _skip_ws(text, cmd_end)
                    # Skip \def\name{value} (layout coordinates in tikzpicture)
                    m_name = _CMD_RE.match(text, p)
                    if m_name:
                        p = _skip_ws(text, m_name.end())
                        if p < n and text[p] == "{":
                            b_end = _match_delim(text, p, "{", "}")
                            if b_end != -1:
                                _blank_span(buf, i, b_end)
                                pos = b_end
                                continue

                if tikz_depth > 0 and cmd == "foreach":
                    # Skip \foreach \i in {...} header up to '{' of body
                    p = cmd_end
                    in_pos = text.find(" in ", p)
                    if in_pos != -1 and in_pos - p < 80:
                        p2 = _skip_ws(text, in_pos + 4)
                        if p2 < n and text[p2] == "{":
                            b_end = _match_delim(text, p2, "{", "}")
                            if b_end != -1:
                                _blank_span(buf, i, b_end)
                                pos = b_end
                                continue

                if cmd in _SKIP_CMDS:
                    p = cmd_end
                    p_ws = _skip_ws(text, p)
                    if p_ws < n and text[p_ws] == "(":
                        pe = _match_delim(text, p_ws, "(", ")")
                        if pe != -1:
                            p = pe
                    p = _skip_opt_args(text, p)
                    if cmd in _SINGLE_ARG_CMDS:
                        if cmd in ("vspace", "hspace") and p < n and text[p] == "*":
                            p += 1
                        p2 = _skip_ws(text, p)
                        if p2 < n and text[p2] == "{":
                            b_end = _match_delim(text, p2, "{", "}")
                            if b_end != -1:
                                p = b_end
                    elif cmd in ("setlength", "addtolength", "fontsize", "renewcommand", "newcommand", "providecommand"):
                        if cmd in ("renewcommand", "newcommand", "providecommand"):
                            # Skip \newcommand{\name}[n][opt]{body}
                            p2 = _skip_ws(text, p)
                            if p2 < n and text[p2] == "{":
                                b_end = _match_delim(text, p2, "{", "}")
                                if b_end != -1:
                                    p = b_end
                            p = _skip_opt_args(text, p)
                            p2 = _skip_ws(text, p)
                            if p2 < n and text[p2] == "{":
                                b_end = _match_delim(text, p2, "{", "}")
                                if b_end != -1:
                                    p = b_end
                        else:
                            for _ in range(2):
                                p2 = _skip_ws(text, p)
                                if p2 < n and text[p2] == "{":
                                    b_end = _match_delim(text, p2, "{", "}")
                                    if b_end == -1:
                                        break
                                    p = b_end
                    elif cmd == "definecolor":
                        for _ in range(3):
                            p2 = _skip_ws(text, p)
                            if p2 < n and text[p2] == "{":
                                b_end = _match_delim(text, p2, "{", "}")
                                if b_end == -1:
                                    break
                                p = b_end
                    elif cmd in ("addplot", "addplot3"):
                        while p < n and text[p] != ";":
                            p += 1
                        if p < n and text[p] == ";":
                            p += 1
                    else:
                        p2 = _skip_ws(text, p)
                        if p2 < n and text[p2] == "{":
                            b_end = _match_delim(text, p2, "{", "}")
                            if b_end != -1:
                                p = b_end
                    _blank_span(buf, i, p)
                    pos = p
                    continue

                if cmd in ("Phasezerotable", "Phaseonetable"):
                    p = _skip_opt_args(text, cmd_end)
                    _blank_span(buf, i, p)
                    for arg_idx in range(1, 5):
                        p2 = _skip_ws(text, p)
                        if p2 >= n or text[p2] != "{":
                            break
                        b_end = _match_delim(text, p2, "{", "}")
                        if b_end == -1:
                            break
                        if arg_idx in (1, 3):
                            _blank_span(buf, p2, b_end)
                        p = b_end
                    pos = p
                    continue

                if cmd in _KEEP_LAST_ARG_CMDS:
                    n_skip = _KEEP_LAST_ARG_CMDS[cmd]
                    p = _skip_opt_args(text, cmd_end)
                    for _ in range(n_skip):
                        p2 = _skip_ws(text, p)
                        if p2 < n and text[p2] == "{":
                            b_end = _match_delim(text, p2, "{", "}")
                            if b_end == -1:
                                break
                            p = b_end
                    p = _skip_opt_args(text, p)
                    _blank_span(buf, i, p)
                    pos = p
                    continue

                if cmd == "texttt":
                    p = _skip_ws(text, cmd_end)
                    if p < n and text[p] == "{":
                        b_end = _match_delim(text, p, "{", "}")
                        if b_end != -1:
                            inner = text[p + 1:b_end - 1]
                            if "/" in inner or _FILE_LIKE_RE.search(inner):
                                _blank_span(buf, i, b_end)
                                pos = b_end
                                continue

                if cmd in ("item", "caption", "section", "subsection", "subsubsection", "paragraph", "chapter"):
                    p = _skip_opt_args(text, cmd_end)
                    _blank_span(buf, i, p)
                    pos = p
                    continue

                pos = cmd_end
                continue

            if i + 1 < n and text[i + 1] == "\\":
                p = _skip_ws(text, i + 2)
                if p < n and text[p] == "[":
                    end = _match_delim(text, p, "[", "]")
                    if end != -1:
                        _blank_span(buf, i + 2, end)
                        pos = end
                        continue
                pos = i + 2
                continue

            pos = i + 1
            continue

        if ch == "_":
            if i + 1 < n and text[i + 1] == "{":
                b_end = _match_delim(text, i + 1, "{", "}")
                if b_end != -1 and _INDEX_INNER_RE.fullmatch(text[i + 2:b_end - 1]):
                    _blank_span(buf, i, b_end)
                    pos = b_end
                    continue
            elif i + 1 < n and text[i + 1].isalnum():
                _blank_span(buf, i, i + 2)
                pos = i + 2
                continue
            pos = i + 1
            continue

        if ch == "^":
            # Skip exponent of a SYMBOL (\sigma^2, x^{2}, \beta^{n}), keep numeric bases (10^{-3}, 2^{15}).
            if _is_symbol_base(text, i):
                m_exp = _SYM_EXP_RE.match(text, i + 1)
                if m_exp:
                    _blank_span(buf, i, m_exp.end())
                    pos = m_exp.end()
                    continue
            pos = i + 1
            continue

        if ch == "(" and tikz_depth > 0:
            c_end = _match_delim(text, i, "(", ")")
            if c_end != -1:
                inner = text[i + 1:c_end - 1]
                if "," in inner and _COORD_INNER_RE.fullmatch(inner):
                    _blank_span(buf, i, c_end)
                    pos = c_end
                    continue
        pos = i + 1

    masked = "".join(buf)

    def _blank_match(m: re.Match[str]) -> str:
        return " " * (m.end() - m.start())

    masked = _LENGTH_RE.sub(_blank_match, masked)
    masked = _LEGEND_YEAR_RE.sub(_blank_match, masked)
    masked = _NAME_PHRASE_RE.sub(_blank_match, masked)
    masked = _STEP_LABEL_RE.sub(_blank_match, masked)
    return masked


def _line_starts(text: str) -> list[int]:
    starts = [0]
    pos = -1
    while True:
        pos = text.find("\n", pos + 1)
        if pos == -1:
            break
        starts.append(pos + 1)
    return starts


def _has_citation_nearby(raw_lines: list[str], line_idx: int) -> bool:
    lo = line_idx
    while lo > 0 and raw_lines[lo - 1].strip():
        lo -= 1
    hi = line_idx
    while hi + 1 < len(raw_lines) and raw_lines[hi + 1].strip():
        hi += 1
    if _CITE_RE.search("\n".join(raw_lines[lo:hi + 1])):
        return True

    depth = 0
    env_start = None
    for j in range(line_idx, -1, -1):
        s = raw_lines[j]
        if _ENV_BOUND_RE.search(s):
            if "\\end{" in s and j != line_idx:
                depth += 1
            if "\\begin{" in s:
                if depth == 0:
                    env_start = j
                    break
                depth -= 1
    if env_start is not None:
        depth = 0
        env_end = len(raw_lines) - 1
        for j in range(env_start, len(raw_lines)):
            s = raw_lines[j]
            if _ENV_BOUND_RE.search(s):
                if "\\begin{" in s:
                    depth += 1
                if "\\end{" in s:
                    depth -= 1
                    if depth == 0:
                        env_end = j
                        break
        if _CITE_RE.search("\n".join(raw_lines[env_start:env_end + 1])):
            return True
    return False


def _clean_snippet(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def find_typed_numbers(text: str, chapter: str = "<string>", is_listing_file: bool = False) -> list[TypedNumber]:
    raw_lines = text.splitlines()
    masked = _mask_latex(text, is_listing_file=is_listing_file)
    starts = _line_starts(text)
    results: list[TypedNumber] = []
    covered_starts: list[int] = []
    covered_ends: list[int] = []
    cite_cache: dict[int, bool] = {}

    def _cite(line_idx: int) -> bool:
        if line_idx not in cite_cache:
            cite_cache[line_idx] = _has_citation_nearby(raw_lines, line_idx) if 0 <= line_idx < len(raw_lines) else False
        return cite_cache[line_idx]

    for m in _POW_RE.finditer(masked):
        s, e = m.start(), m.end()
        covered_starts.append(s)
        covered_ends.append(e)
        line_no = bisect.bisect_right(starts, s)
        raw_line = raw_lines[line_no - 1] if 1 <= line_no <= len(raw_lines) else ""
        num = _clean_snippet(m.group(0))
        ctx = _clean_snippet(masked[max(0, s - 22):min(len(masked), e + 22)])
        results.append(TypedNumber(
            chapter=chapter,
            line=line_no,
            number=num,
            context=ctx,
            sentence=_clean_snippet(raw_line),
            has_citation=_cite(line_no - 1),
        ))

    for m in _NUM_RE.finditer(masked):
        s, e = m.start(1), m.end(1)
        idx = bisect.bisect_right(covered_starts, s) - 1
        if idx >= 0 and e <= covered_ends[idx]:
            continue
        line_no = bisect.bisect_right(starts, s)
        raw_line = raw_lines[line_no - 1] if 1 <= line_no <= len(raw_lines) else ""
        num = m.group(1)
        ctx = _clean_snippet(masked[max(0, s - 22):min(len(masked), e + 22)])
        results.append(TypedNumber(
            chapter=chapter,
            line=line_no,
            number=num,
            context=ctx,
            sentence=_clean_snippet(raw_line),
            has_citation=_cite(line_no - 1),
        ))

    results.sort(key=lambda r: (r.line, r.context))
    return results


def _is_generated(path: pathlib.Path) -> bool:
    try:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            first = fh.readline()
    except OSError:
        return False
    return "GENERATED" in first


def discover_files(
    monography_dir: pathlib.Path,
    chapter_names: tuple[str, ...] = CONTENT_CHAPTERS,
) -> list[tuple[str, pathlib.Path]]:
    """Return ordered list of ``(label, path)`` for chapters and every non-generated ``\\input`` file."""
    chapters_dir = monography_dir / "chapters"
    seen: set[pathlib.Path] = set()
    ordered: list[tuple[str, pathlib.Path]] = []

    def _visit(label: str, path: pathlib.Path) -> None:
        resolved = path.resolve()
        if resolved in seen or not path.exists() or _is_generated(path):
            return
        seen.add(resolved)
        ordered.append((label, path))
        txt = _strip_comments(path.read_text(encoding="utf-8", errors="ignore"))
        for m in _INPUT_RE.finditer(txt):
            rel = m.group(1).strip()
            cand = monography_dir / rel
            if not cand.exists() and not rel.endswith(".tex"):
                cand = monography_dir / (rel + ".tex")
            if cand.exists():
                child_label = str(cand.relative_to(monography_dir))
                _visit(child_label, cand)

    for name in chapter_names:
        p = chapters_dir / name
        if p.exists():
            _visit(name, p)
    return ordered


def load_allowlist(csv_path: pathlib.Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _save_allowlist(csv_path: pathlib.Path, rows: list[dict[str, str]]) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["chapter", "number", "context", "reason"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ("chapter", "number", "context", "reason")})


def match_findings_to_allowlist(
    findings: list[TypedNumber],
    rows: list[dict[str, str]],
    threshold: float = FUZZY_THRESHOLD,
) -> tuple[list[TypedNumber], list[int], list[tuple[int, int]], list[tuple[dict[str, str], str]]]:
    """Two-pass match: exact context first, then best fuzzy match >= threshold for same (chapter, number).

    Returns:
      - ``unlisted``: findings with no matching row.
      - ``stale_idxs``: indices into ``rows`` that matched no finding.
      - ``fuzzy_updates``: list of ``(row_idx, finding_idx)`` matched in pass 2.
      - ``invalid``: list of ``(row, msg)`` for bad reasons or ``citation`` without ``\\cite*``.
    """
    invalid: list[tuple[dict[str, str], str]] = []
    valid_row_idxs: list[int] = []
    exact_buckets: dict[tuple[str, str, str], list[int]] = defaultdict(list)

    for idx, row in enumerate(rows):
        reason = row.get("reason", "").strip()
        if reason not in ALLOWED_REASONS:
            invalid.append((row, f"invalid reason {reason!r}; allowed: {sorted(ALLOWED_REASONS)}"))
            continue
        valid_row_idxs.append(idx)
        key = (row["chapter"].strip(), row["number"].strip(), row["context"].strip())
        exact_buckets[key].append(idx)

    # Pass 1: exact context match
    unmatched_f_idxs: list[int] = []
    matched_r_idxs: set[int] = set()
    invalid_cited: set[int] = set()

    def _check_cite(r_idx: int, f: TypedNumber) -> None:
        if rows[r_idx]["reason"].strip() == "citation" and not f.has_citation:
            if r_idx not in invalid_cited:
                invalid.append((rows[r_idx], f"reason is 'citation' but no \\cite* found in sentence or table (line {f.line})"))
                invalid_cited.add(r_idx)

    for f_idx, f in enumerate(findings):
        key = (f.chapter, f.number, f.context)
        bucket = exact_buckets.get(key)
        if bucket:
            r_idx = bucket.pop(0)
            matched_r_idxs.add(r_idx)
            _check_cite(r_idx, f)
        else:
            unmatched_f_idxs.append(f_idx)

    # Pass 2: fuzzy context match among remaining of the same (chapter, number)
    rem_f_by_cn: dict[tuple[str, str], list[int]] = defaultdict(list)
    for f_idx in unmatched_f_idxs:
        f = findings[f_idx]
        rem_f_by_cn[(f.chapter, f.number)].append(f_idx)

    rem_r_by_cn: dict[tuple[str, str], list[int]] = defaultdict(list)
    for r_idx in valid_row_idxs:
        if r_idx not in matched_r_idxs:
            row = rows[r_idx]
            rem_r_by_cn[(row["chapter"].strip(), row["number"].strip())].append(r_idx)

    fuzzy_updates: list[tuple[int, int]] = []
    matched_f_idxs_p2: set[int] = set()

    for cn, f_list in rem_f_by_cn.items():
        r_list = rem_r_by_cn.get(cn)
        if not r_list:
            continue
        pairs: list[tuple[float, int, int]] = []
        for r_idx in r_list:
            r_ctx = rows[r_idx]["context"].strip()
            for f_idx in f_list:
                ratio = difflib.SequenceMatcher(None, r_ctx, findings[f_idx].context).ratio()
                if ratio >= threshold:
                    pairs.append((ratio, r_idx, f_idx))
        pairs.sort(reverse=True)
        used_r: set[int] = set()
        used_f: set[int] = set()
        for _, r_idx, f_idx in pairs:
            if r_idx in used_r or f_idx in used_f:
                continue
            used_r.add(r_idx)
            used_f.add(f_idx)
            matched_r_idxs.add(r_idx)
            matched_f_idxs_p2.add(f_idx)
            fuzzy_updates.append((r_idx, f_idx))
            _check_cite(r_idx, findings[f_idx])

    unlisted = [findings[i] for i in unmatched_f_idxs if i not in matched_f_idxs_p2]
    stale_idxs = [i for i in valid_row_idxs if i not in matched_r_idxs]
    return unlisted, stale_idxs, fuzzy_updates, invalid


def collect_findings(
    chapters_dir: pathlib.Path,
    chapter_names: tuple[str, ...] = CONTENT_CHAPTERS,
    follow_inputs: bool = True,
) -> list[TypedNumber]:
    findings: list[TypedNumber] = []
    if follow_inputs and chapters_dir.name == "chapters":
        files = discover_files(chapters_dir.parent, chapter_names)
    else:
        files = [(name, chapters_dir / name) for name in chapter_names if (chapters_dir / name).exists()]
    for label, path in files:
        is_listing = label.startswith("listings/")
        findings.extend(find_typed_numbers(path.read_text(encoding="utf-8"), chapter=label, is_listing_file=is_listing))
    return findings


def check_chapters(
    chapters_dir: pathlib.Path,
    allowlist_path: pathlib.Path,
    chapter_names: tuple[str, ...] = CONTENT_CHAPTERS,
    follow_inputs: bool = True,
    threshold: float = FUZZY_THRESHOLD,
) -> tuple[list[TypedNumber], list[dict[str, str]], list[tuple[dict[str, str], str]]]:
    rows = load_allowlist(allowlist_path)
    findings = collect_findings(chapters_dir, chapter_names, follow_inputs=follow_inputs)
    unlisted, stale_idxs, _, invalid = match_findings_to_allowlist(findings, rows, threshold=threshold)
    stale = [rows[i] for i in stale_idxs]
    return unlisted, stale, invalid


def refresh_allowlist(
    chapters_dir: pathlib.Path,
    allowlist_path: pathlib.Path,
    chapter_names: tuple[str, ...] = CONTENT_CHAPTERS,
    follow_inputs: bool = True,
    threshold: float = FUZZY_THRESHOLD,
) -> tuple[int, int, int]:
    """Update fuzzy-matched contexts and remove stale rows. NEVER adds new entries."""
    rows = load_allowlist(allowlist_path)
    findings = collect_findings(chapters_dir, chapter_names, follow_inputs=follow_inputs)
    unlisted, stale_idxs, fuzzy_updates, _ = match_findings_to_allowlist(findings, rows, threshold=threshold)
    stale_set = set(stale_idxs)
    for r_idx, f_idx in fuzzy_updates:
        rows[r_idx] = dict(rows[r_idx])
        rows[r_idx]["context"] = findings[f_idx].context
    new_rows = [row for idx, row in enumerate(rows) if idx not in stale_set]
    _save_allowlist(allowlist_path, new_rows)
    return len(fuzzy_updates), len(stale_idxs), len(unlisted)


def main() -> int:
    repo = pathlib.Path(__file__).resolve().parents[4]
    ap = argparse.ArgumentParser(description="Check or refresh thesis typed_numbers_allowed.csv")
    ap.add_argument("--chapters-dir", type=pathlib.Path, default=repo / "documentation/00-thesis/monography/chapters")
    ap.add_argument("--allowlist", type=pathlib.Path, default=repo / "documentation/00-thesis/monography/typed_numbers_allowed.csv")
    ap.add_argument("--refresh", action="store_true", help="update drifted contexts and drop stale rows (never adds)")
    ap.add_argument("--no-inputs", action="store_true", help="do not follow \\input files")
    args = ap.parse_args()

    if args.refresh:
        upd, rem, unl = refresh_allowlist(args.chapters_dir, args.allowlist, follow_inputs=not args.no_inputs)
        print(f"[typed-numbers] refreshed: updated={upd}, removed_stale={rem}, unlisted_remaining={unl}")
        return 0 if unl == 0 else 1

    unlisted, stale, invalid = check_chapters(args.chapters_dir, args.allowlist, follow_inputs=not args.no_inputs)
    print(f"[typed-numbers] unlisted={len(unlisted)}, stale={len(stale)}, invalid={len(invalid)}")
    return 0 if not (unlisted or stale or invalid) else 1


if __name__ == "__main__":
    sys.exit(main())
