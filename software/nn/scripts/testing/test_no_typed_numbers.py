"""CI lock: refuse any number typed by hand in thesis chapters unless allowed with a reason.

Fast, zero database, zero LaTeX compilation.
"""

from __future__ import annotations

import csv
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[4]
LIB_DIR = REPO / "software/nn/scripts/lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import typed_numbers as tn  # noqa: E402

CHAPTERS_DIR = REPO / "documentation/00-thesis/monography/chapters"
ALLOWLIST_PATH = REPO / "documentation/00-thesis/monography/typed_numbers_allowed.csv"


def _write_allowlist(path: pathlib.Path, rows: list[tuple[str, str, str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["chapter", "number", "context", "reason"])
        w.writerows(rows)


def test_typed_result_is_refused(tmp_path: pathlib.Path) -> None:
    ch = tmp_path / "ch.tex"
    ch.write_text("O classificador obteve erro de 0,142 na base.\n", encoding="utf-8")
    allow = tmp_path / "allowed.csv"
    _write_allowlist(allow, [])
    unlisted, stale, invalid = tn.check_chapters(tmp_path, allow, ("ch.tex",))
    assert len(unlisted) == 1
    assert unlisted[0].number == "0,142"
    assert unlisted[0].line == 1
    assert not stale
    assert not invalid


def test_key_passes(tmp_path: pathlib.Path) -> None:
    ch = tmp_path / "ch.tex"
    ch.write_text(
        r"O classificador obteve erro de \tn{pf01.best.eer} em \tnen{proto.k} dobras." + "\n",
        encoding="utf-8",
    )
    allow = tmp_path / "allowed.csv"
    _write_allowlist(allow, [])
    unlisted, stale, invalid = tn.check_chapters(tmp_path, allow, ("ch.tex",))
    assert not unlisted
    assert not stale
    assert not invalid


def test_stale_entry_is_refused(tmp_path: pathlib.Path) -> None:
    ch = tmp_path / "ch.tex"
    ch.write_text(r"Texto limpo sem o numero antigo \tn{proto.k}." + "\n", encoding="utf-8")
    allow = tmp_path / "allowed.csv"
    _write_allowlist(allow, [("ch.tex", "42", "texto antigo 42 aqui", "pending")])
    unlisted, stale, invalid = tn.check_chapters(tmp_path, allow, ("ch.tex",))
    assert not unlisted
    assert len(stale) == 1
    assert stale[0]["number"] == "42"
    assert not invalid


def test_citation_without_citation_is_refused(tmp_path: pathlib.Path) -> None:
    text = "O método alcançou 95% de acerto no conjunto.\n"
    ch = tmp_path / "ch.tex"
    ch.write_text(text, encoding="utf-8")
    findings = tn.find_typed_numbers(text, chapter="ch.tex")
    assert len(findings) == 1
    allow = tmp_path / "allowed.csv"
    _write_allowlist(allow, [(findings[0].chapter, findings[0].number, findings[0].context, "citation")])
    unlisted, stale, invalid = tn.check_chapters(tmp_path, allow, ("ch.tex",))
    assert not unlisted
    assert not stale
    assert len(invalid) == 1
    assert "no \\cite*" in invalid[0][1]


def test_citation_with_citeonline_passes(tmp_path: pathlib.Path) -> None:
    text = r"Segundo \citeonline{foo2020}, o método alcançou 95% de acerto." + "\n"
    ch = tmp_path / "ch.tex"
    ch.write_text(text, encoding="utf-8")
    findings = tn.find_typed_numbers(text, chapter="ch.tex")
    assert len(findings) == 1
    allow = tmp_path / "allowed.csv"
    _write_allowlist(allow, [(findings[0].chapter, findings[0].number, findings[0].context, "citation")])
    unlisted, stale, invalid = tn.check_chapters(tmp_path, allow, ("ch.tex",))
    assert not unlisted
    assert not stale
    assert not invalid


def test_tikz_coords_skipped_node_text_caught(tmp_path: pathlib.Path) -> None:
    text = (
        "\\begin{tikzpicture}\n"
        "\\draw[line width=0.5pt] (0, 0) -- (3.5, 4.2);\n"
        "\\node[draw] (a) at (1.5, 2.0) {Etapa 42};\n"
        "\\end{tikzpicture}\n"
    )
    findings = tn.find_typed_numbers(text, chapter="ch.tex")
    assert [f.number for f in findings] == ["42"]


def test_subscripts_skipped_exponents_caught() -> None:
    text = r"A distância $D_{1,0}$ usa $x_1$ e taxa $10^{-3}$." + "\n"
    findings = tn.find_typed_numbers(text, chapter="ch.tex")
    assert [f.number for f in findings] == ["10^{-3}"]


def test_the_portuguese_word_em_is_not_a_unit() -> None:
    text = r"O acerto subiu de 213 em cada base, e 0,31 em outra; \\hspace*{2em} \\rule{0.4\\linewidth}{1pt}".replace("\\\\", "\\") + "\n"
    assert [f.number for f in tn.find_typed_numbers(text, chapter="ch.tex")] == ["213", "0,31"]


def test_a_listing_checks_its_caption_and_its_values_but_not_the_names_of_keys() -> None:
    text = (r"\begin{lstlisting}[language=C, caption={Limite de 7\,s em \tn{p00.n.wavelets} casos}, label={lst:x9}]" + "\n"
            r"int n = (*@\lstnum{\tnen{p00.n.wavelets}}@*); /* 42 */" + "\n" + r"\end{lstlisting}" + "\n")
    assert [f.number for f in tn.find_typed_numbers(text, chapter="listings/x.c.tex", is_listing_file=True)] == ["7", "42"]


def test_comments_and_listings_skipped() -> None:
    text = (
        "% comentário com 999\n"
        "\\begin{lstlisting}\n"
        "int x = 12345;\n"
        "\\end{lstlisting}\n"
        "Texto real com 7.\n"
    )
    findings = tn.find_typed_numbers(text, chapter="ch.tex")
    assert [f.number for f in findings] == ["7"]


def test_word_changed_near_number_passes(tmp_path: pathlib.Path) -> None:
    orig = "O modelo obteve erro de 0,142 na validação cruzada.\n"
    edited = "O classificador obteve erro de 0,142 na validação cruzada.\n"
    f0 = tn.find_typed_numbers(orig, chapter="ch.tex")
    allow = tmp_path / "allowed.csv"
    _write_allowlist(allow, [(f0[0].chapter, f0[0].number, f0[0].context, "pending")])
    (tmp_path / "ch.tex").write_text(edited, encoding="utf-8")
    unlisted, stale, invalid = tn.check_chapters(tmp_path, allow, ("ch.tex",), follow_inputs=False)
    assert not unlisted
    assert not stale
    assert not invalid


def test_second_equal_number_in_another_sentence_refused(tmp_path: pathlib.Path) -> None:
    orig = "O modelo obteve erro de 0,142 na validação.\n"
    edited = (
        "O modelo obteve erro de 0,142 na validação.\n"
        "Outro texto qualquer também cita 0,142 aqui.\n"
    )
    f0 = tn.find_typed_numbers(orig, chapter="ch.tex")
    allow = tmp_path / "allowed.csv"
    _write_allowlist(allow, [(f0[0].chapter, f0[0].number, f0[0].context, "pending")])
    (tmp_path / "ch.tex").write_text(edited, encoding="utf-8")
    unlisted, stale, invalid = tn.check_chapters(tmp_path, allow, ("ch.tex",), follow_inputs=False)
    assert len(unlisted) == 1
    assert unlisted[0].number == "0,142"
    assert not stale
    assert not invalid


def test_refresh_updates_and_removes_never_adds(tmp_path: pathlib.Path) -> None:
    f0 = tn.find_typed_numbers("O modelo obteve erro de 0,142 na validação.\n", chapter="ch.tex")
    allow = tmp_path / "allowed.csv"
    _write_allowlist(allow, [
        (f0[0].chapter, f0[0].number, f0[0].context, "pending"),
        ("ch.tex", "99", "texto removido 99 antigo", "pending"),
    ])
    (tmp_path / "ch.tex").write_text(
        "O classificador obteve erro de 0,142 na validação.\n"
        "Um valor novo 777 apareceu.\n",
        encoding="utf-8",
    )
    upd, rem, unl = tn.refresh_allowlist(tmp_path, allow, ("ch.tex",), follow_inputs=False)
    assert upd == 1
    assert rem == 1
    assert unl == 1
    rows = tn.load_allowlist(allow)
    assert len(rows) == 1
    assert rows[0]["number"] == "0,142"
    assert "icador obteve erro de 0,142" in rows[0]["context"]


def test_symbol_exponents_and_legend_year_skipped() -> None:
    text = (
        r"A variância é $\sigma^2 = x^{2} + \beta^{n}$, com escala $10^{-3}$ e $2^{15}$." + "\n"
        r"\legend{Fonte: Elaborado pelo autor, 2026.}" + "\n"
    )
    findings = tn.find_typed_numbers(text, chapter="ch.tex")
    assert [f.number for f in findings] == ["10^{-3}", "2^{15}"]


def test_follow_inputs_skips_generated_and_checks_images_listings(tmp_path: pathlib.Path) -> None:
    ch_dir = tmp_path / "chapters"
    img_dir = tmp_path / "images"
    lst_dir = tmp_path / "listings"
    tab_dir = tmp_path / "tables"
    for d in (ch_dir, img_dir, lst_dir, tab_dir):
        d.mkdir()
    (ch_dir / "c.tex").write_text(
        "\\input{images/fig}\n\\input{listings/code}\n\\input{tables/gen}\n",
        encoding="utf-8",
    )
    (img_dir / "fig.tex").write_text(
        "\\begin{tikzpicture}\\node (a) at (1.5, 2.0) {Valor 17};\\end{tikzpicture}\n",
        encoding="utf-8",
    )
    (lst_dir / "code.tex").write_text(
        "\\begin{lstlisting}\n// comentario 23\n\\end{lstlisting}\n",
        encoding="utf-8",
    )
    (tab_dir / "gen.tex").write_text(
        "% GENERATED by script\n9999\n",
        encoding="utf-8",
    )
    findings = tn.collect_findings(ch_dir, ("c.tex",), follow_inputs=True)
    assert [(f.chapter, f.number) for f in findings] == [
        ("images/fig.tex", "17"),
        ("listings/code.tex", "23"),
    ]


def test_thesis_chapters_have_no_unlisted_typed_numbers() -> None:
    assert ALLOWLIST_PATH.exists(), f"missing allow-list: {ALLOWLIST_PATH}"
    unlisted, stale, invalid = tn.check_chapters(CHAPTERS_DIR, ALLOWLIST_PATH)
    msgs: list[str] = []
    if unlisted:
        msgs.append(f"{len(unlisted)} unlisted typed number(s):")
        for f in unlisted[:25]:
            msgs.append(
                f"  {f.chapter}:{f.line}: [{f.number}] | {f.sentence}\n"
                "    -> create a \\tn{...} key in thesis_build_text_numbers.py, "
                "or add to typed_numbers_allowed.csv with a valid reason."
            )
    if stale:
        msgs.append(f"{len(stale)} stale allow-list row(s) (no longer found in chapter):")
        for row in stale[:25]:
            msgs.append(f"  {row['chapter']}: [{row['number']}] | {row['context']}")
    if invalid:
        msgs.append(f"{len(invalid)} invalid allow-list row(s):")
        for row, why in invalid[:25]:
            msgs.append(f"  {row.get('chapter')}: [{row.get('number')}] -> {why}")
    assert not msgs, "\n".join(msgs)
