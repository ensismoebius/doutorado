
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
  DO: Use one real example carried all the way through, with actual values from the
      project (256 features, T=16, 32 rows).
  AVOID: Avoid abstract placeholders (foo, X, "some value") and avoid switching examples
      mid-explanation.

- RULE: SHOW_THE_SHAPE
  DO: Draw it. An ASCII table, a row layout, a spike raster, a mermaid flow — whatever
      makes the structure visible.
  AVOID: Do not describe a data layout in prose alone. If it has rows, columns, or an
      order, the reader must be able to SEE it.

- RULE: CONTRAST_TABLE
  DO: When two things are confusable, put them side by side in a table with a column that
      answers what each one *answers* ("how long" vs "how many").
  AVOID: Never explain only the one being asked about; the confusion lives in the pair.

- RULE: SAME_INPUT_DIFFERENT_MEANING
  DO: Where a setting changes interpretation rather than value, show the SAME input under
      both settings and state the consequence of each.
  AVOID: Do not say a setting is "important" without demonstrating what breaks.

- RULE: NAME_THE_FAILURE
  DO: State what goes wrong if it is misunderstood, and whether it fails loudly or
      silently. Silent failures deserve the most words.
  AVOID: Never leave the reader thinking a mistake would be obvious when it would not be.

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

Checklist before sending an explanation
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
