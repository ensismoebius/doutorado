
# didactic-explanation

Goal
- Explain any concept, symbol, or failure so a reader who has never seen this codebase
  understands it — building from first principles, not from vocabulary they lack.

Trigger
- Any time you explain what something *means*: a config field, an invariant, a bug, a
  design decision, a test failure, a wiki page, or a code comment answering "why".
- Also when the user says "I don't understand", "be more didactic", "what does X mean",
  or asks the same question twice — the second ask means the first answer failed.

Rules

- RULE: KNOW_THE_READER
  DO: Before writing, name the reader and what they already know, then detail only what lies
      outside their field. Spell out step by step what is new to them (pre-training: names and
      meaning of each concept before the mechanism); state plainly and briefly what they
      already master. THE THESIS COMMITTEE IS MIXED (2026-12-16): signal processing,
      computing, and possibly biological sciences and humanities. So in the thesis no
      technical term, symbol or step may be assumed: every explanation must reach a
      non-specialist (a biologist reading the wavelet part, a signal-processing engineer
      reading the EEG physiology, a humanities reader reading any of it) — plain words first,
      each term defined where it first appears, each calculation shown step by step. Being
      brief is allowed only where the text already explained the idea earlier, with a
      pointer back to that explanation (the results chapter can cite the background chapter
      instead of repeating it).
  AVOID: Never write one level of detail for every reader. Steps that help a novice
      (redundant representations, every intermediate step) are neutral or harmful for an
      expert (expertise reversal effect, Kalyuga et al. 2003), and an explanation pitched
      above the reader's prior knowledge does not work at all (Wittwer & Renkl 2008).
  Evidence: Wittwer & Renkl 2008, "Why instructional explanations often do not work",
      Educational Psychologist; Kalyuga, Ayres, Chandler & Sweller 2003, "The expertise
      reversal effect", Educational Psychologist; Mayer, pre-training principle. Read from
      abstracts and syntheses (2026-12-16); check the originals before citing them in a text.

- RULE: WHY_BEFORE_WHAT
  DO: Open with the problem the thing exists to solve. ("A spiking neuron can't act on a
      single snapshot — it needs a sequence to charge up in.")
  AVOID: Never open with a definition, a signature, or a type. A definition given before
      the motivation is memorised, not understood.

- RULE: CONCRETE_NUMBERS
  DO: Use one example carried all the way through. To show a MECHANISM, use the smallest
      case that shows it, with numbers the reader can check mentally (the thesis's wavelet
      section uses the signal s = {1, 2, 3, 4} and the Haar filter). To support a CLAIM about
      this project, use the project's real values (generated, never typed by hand).
  AVOID: Avoid abstract placeholders (foo, X, "some value") and avoid switching examples
      mid-explanation.

- RULE: SHOW_THE_SHAPE
  DO: Draw it. An ASCII table, a row layout, a spike raster, a mermaid flow — whatever
      makes the structure visible.
      THESIS PREFERRED MODEL (2026-12-19, `images/researchQuestion4.pdf`): for
      conceptual/experimental comparisons, draw a left-to-right numbered flow
      (`1. setup fixo -> elemento compartilhado -> 2a/2b ramos contrastados ->
      métrica/diferença final`), filled with concrete real thesis examples inside
      color-coded chips (e.g. `/a/`, `/e/`, `arriba`, `abajo`, `derecha` vs. `/i/`,
      `/o/`, `/u/`, `adelante`, `atrás`). Show explicitly what stays fixed vs. what
      changes, add a 1-line takeaway below, and place each figure directly beside
      its own question/topic instead of bundling several questions into one figure.
  AVOID: Do not describe a data layout in prose alone. If it has rows, columns, or an
      order, the reader must be able to SEE it. Avoid abstract placeholders (`E1..E10`,
      foo/bar) or disconnected flat rows when a real causal flow can be shown.

- RULE: CONTRAST_TABLE
  DO: When two things are confusable, put them side by side in a table with a column that
      answers what each one *answers* ("how long" vs "how many").
  AVOID: Never explain only the one being asked about; the confusion lives in the pair.
  SCOPE: Only for two things the reader has already met. In the thesis, never bring in an
      alternative that is not used just to contrast it (EVERY_PASSAGE_EARNS_ITS_PLACE in
      `clear-portuguese-writing.md`): it creates the confusion this rule is meant to solve.

- RULE: SAME_INPUT_DIFFERENT_MEANING
  DO: Where a setting changes interpretation rather than value, show the SAME input under
      both settings and state the consequence of each.
  AVOID: Do not say a setting is "important" without demonstrating what breaks.

- RULE: NAME_THE_FAILURE
  DO: State what goes wrong if it is misunderstood, and whether it fails loudly or
      silently. Silent failures deserve the most words.
  AVOID: Never leave the reader thinking a mistake would be obvious when it would not be.
  THESIS: say it in plain words ("nada no resultado avisa que...", "o programa para com uma
      mensagem"). The words "loud", "silent", "silenciosa", "nenhum número denuncia" are
      this guide's working vocabulary; they leaked into the thesis and made it cryptic.
      Also avoid speculative "what-if" detours between a problem and its solution in thesis
      prose (e.g., "Nada falha se a correção faltar: ..." between attenuation and
      pre-emphasis — state the problem and go straight to the solution; 2026-12-19).

- RULE: PLAIN_WORDS_FIRST
  DO: Use the ordinary word, then introduce the technical term once the idea has landed.
      ("a little movie instead of a single photo" → then "sequence" → then "BPTT unroll").
  AVOID: Avoid jargon chains (time-major, unroll, straight-through estimator) before the
      underlying idea exists in the reader's head.

- RULE: LAYERED_DEPTH
  DO: Structure so the reader can stop early: intuition first, mechanics second, code
      third, edge cases last. Use headings so the layers are skippable.
  AVOID: Do not front-load the hardest paragraph.

- RULE: ADMIT_THE_TRAP
  DO: If the design itself is confusing (near-identical names, inverted sign, misleading
      label), say so plainly and propose the fix.
  AVOID: Never defend a confusing design by explaining it harder. If you had to re-check
      it while writing, the reader will too — say that.

- RULE: NO_FALSE_FLUENCY
  DO: Mark what is measured vs. reasoned. ("Verified by test X" vs "from reading the code,
      unverified".)
  AVOID: Never let a smooth explanation imply evidence you do not have.

Long-form text read by humans (thesis, papers, wiki pages): the reading must be linear

Why this section exists (2026-12-16). The author read the thesis and found the sections
written by Claude cryptic and the ones the author wrote easy to follow. Measured on chapter 2:
sentence length was NOT the difference (about 21 words per sentence in both). What differed:

| | 2.1.4 wavelets (author) | 2.1.5 paraconsistent (author) | 2.1.5.1 D penalizado (Claude) | 2.1.3.10 Bark/Mel no EEG (Claude) |
|---|---|---|---|---|
| dash asides (---) | 4 | 3 | 12 | 16 |
| references to later chapters | 0 | 0 | 3 | 3 |
| intensifiers (exatamente, justamente...) | 0 | 1 | 10 | 9 |

and, read by hand: Claude's sections used concepts and numbers the reader had not met yet
(Fase 00, autoencoder, latente, codificação, ranking, "extrator vencedor"), narrated the
development history inside the explanation ("durante o desenvolvimento...", "uma primeira
tentativa foi testada e descartada"), generalized symbolically before any concrete case
("(α,β)=(k,k) desliza sobre o eixo G1=0"), used metaphors ("cego", "degenera", "disfarçada",
"polos"), and called a number "relativamente baixo" without giving the range it lives in.
The author makes the reader go back and forth zero times; Claude made them do it constantly.

- RULE: DEFINE_BEFORE_USE
  DO: Every concept, symbol, acronym and number is explained before it is used, or exactly
      where it first appears. Read the text in order and ask, at each sentence: does the
      reader already know every word here? If a passage needs a concept that comes later,
      MOVE the passage (or the concept), do not point forward.
  AVOID: A forward reference the reader must follow to understand the sentence. A forward
      pointer is allowed only as optional "more detail in X", and the sentence must be fully
      understandable without following it.
  CHECK: list the technical terms of the section and the line where each is first used and
      where it is explained; every "used" line must come after its "explained" line.

- RULE: BACKGROUND_STANDS_ALONE
  DO: The background chapter explains concepts and needs nothing from the method or results
      chapters. A choice of this thesis that depends on the method (Fase 00, configurations,
      rankings, winners, measured levels) is described in the method chapter, where those
      concepts exist; the background chapter may say it in plain words with an optional
      pointer.
  AVOID: "Nesta tese" add-ons in a background section that bring in method or result numbers.

- RULE: SHOW_THEN_NAME
  DO: Let the reader see the thing, then give it its name, in bold, where it is defined:
      "Percebe-se que ... a aplicação dos filtros ... ocorreu apenas uma vez. Sendo assim, se
      diz que o sinal recebeu uma transformação de nível 1." One new concept per paragraph.
  AVOID: Naming three new things in one sentence; using a name before showing what it names.

- RULE: STEPS_IN_EXECUTION_ORDER
  DO: Describe a procedure in the order it runs, and mark each step with a connective that
      tells the reader where they are: "O processo inicia-se...", "Em seguida...", "Montada a
      matriz...", "Realizada a multiplicação...", "Na sequência...", "Finalmente...".
  AVOID: Starting from the result or the exception and explaining the procedure backwards.

- RULE: VARIABLES_BEFORE_FORMULA
  DO: Before a formula, list every variable in words ("Seja: N a quantidade de classes; X a
      quantidade de vetores por classe; ..."); then the formula; then a numeric example right
      after it, in a displayed equation, step by step. Instantiate notation with a small case
      ("Se o número de classes for quatro, elas serão C1, C2, C3, C4").
  AVOID: A formula whose symbols are explained after it, or not at all.

- RULE: EXTREMES_BEFORE_GENERAL
  DO: When a quantity varies continuously, show its extreme cases first (the four vertices
      Verdade, Ambiguidade, Falsidade, Indefinição), then the general case ("No entanto, é
      improvável que os valores assumam valores inteiros...").

- RULE: STATE_THE_SCOPE
  DO: Say what will not be covered and why ("os filtros de síntese ... não serão abordados:
      eles somente interessariam caso houvesse a necessidade da transformada inversa"), so the
      reader does not wait for it.

- RULE: NUMBERS_WITH_CONTEXT
  DO: A number appears only when the reader knows what it measures, its range, and which
      side is good. Before saying √2 ≈ 1,41 is "baixo", say that the distance goes from 0
      (best) to 2 (worst) and give the values of real cases next to it.
  AVOID: Numbers from experiments the reader has not met (counts of configurations, a
      wavelet's code name, a result) in a section that explains a concept.

- RULE: CONCEPT_BEFORE_HISTORY
  DO: Explain the concept as it is now. If the history of how it was reached helps (an
      alternative that failed, an incident during development), tell it after the concept,
      in one or two plain sentences, or in the method/results chapter.
  AVOID: "Durante o desenvolvimento desta tese...", "uma primeira tentativa foi testada e
      descartada..." in the middle of a definition.

- RULE: HUMAN_NAMES_NOT_CODE_NAMES
  DO: Name things as a reader would: "a escala linear", "a wavelet de Daubechies com 32
      coeficientes", "a mesma até a última casa decimal".
  AVOID: Code identifiers and working vocabulary: "lfcc (nome que o código dá...)",
      "daub32", "bit a bit", "ruído de ponto flutuante", "eixo da escala", "braço", "célula",
      "varredura", "ranking", "vencedor", file names and config keys in running text.

Model sections (imitate these): thesis ch. 2, 2.1.4 "Filtros digitais wavelet" (scope stated,
one term per paragraph in bold at its definition, the algorithm built step by step on
s = {1, 2, 3, 4}, the name "nível 1" given after the reader saw it) and 2.1.5 "Engenharia
paraconsistente de características" (opens with the question the tool answers, notation
instantiated with four classes, "Seja:" before each formula, extreme cases before the
continuous plane, a figure for each calculation). Anti-model: 2.1.5.1 and 2.1.3.10 as they
were on 2026-12-16 (git show 3679f47e6:documentation/00-thesis/monography/chapters/07-bibliographicRevision.tex).

Checklist before sending an explanation
- [ ] Read in order: is every term, symbol, acronym and number explained before (or where) it
      is first used? Would the reader ever need to jump ahead or back?
- [ ] One new concept per paragraph, named in bold where it is defined, after it was shown?
- [ ] Procedures in execution order, variables listed before each formula, a small example
      right after it?
- [ ] No development history, metaphors, intensifiers or code names inside the explanation?
- [ ] Is the reader named, and is the detail matched to what they already know (step by step
      outside their field, brief inside it)?
- [ ] Does it open with the problem, not the definition?
- [ ] Is there one concrete example with real numbers, carried throughout?
- [ ] Is the structure drawn, not just described?
- [ ] Are confusable things contrasted in a table?
- [ ] Is the failure mode named, and its loud/silent nature stated?
- [ ] Could a reader stop after the first section and still be correct, just less complete?

Worked reference
- `.wiki/Concepts/Time-Steps.md` is the canonical example of this format: motivation →
  spike-raster picture → flat-tensor problem → the one line of code → same-tensor-two-
  meanings table → why the default was banned → pitfalls.
