# item-review

Goal
- Review a text the author owns (thesis chapter, appendix, abstract, paper section, wiki page)
  item by item: Claude finds and verifies the problems, the author decides each one with the old
  text, the new text and the reason in front of them, and only then the file changes.
- Adopted as the standard review on 2026-12-24, at the author's request, after chapters 1-5,
  the abstracts and the appendices were reviewed this way.

Trigger
- "faça a revisão do capítulo/seção/arquivo X", "faça a mesma revisão em X", "revise item a item",
  `/item-review <target>`.
- Replacing a term across the text ("troque a palavra X item a item"): each group of occurrences
  with the same meaning is one item.
- NOT for code review (`/code-review`) and not for a single correction the author has already
  dictated: apply that one directly.

Flow

    1. read all  ->  2. verify  ->  3. list items  ->  4. ask item k  ->  5. apply item k
                                                             ^                  |
                                                             +---- next item ---+
                                    6. compile + check  ->  7. report  ->  8. offer the commit

Rules

- RULE: READ_THE_WHOLE_TARGET_FIRST
  DO: Read the target from start to end, plus the passages elsewhere that it cites or that cite it.
      Judge it with `/clear-portuguese-writing` (Portuguese) and `/didactic-explanation`.
  LOOK FOR: contradictions between passages; a claim nobody measured; a wrong or hand-typed number;
      an undefined term, or two names for one thing; internal names (code, file or run names the
      reader does not know); a reference that points to the wrong place; repetition inside a
      passage; work history; an example whose values are not those of the study.

- RULE: VERIFY_BEFORE_ASKING
  DO: Confirm every fact an item rests on in its source (code, results, generated tables, cited
      paper), and recompute every number and comparison with NumPy/SymPy, before writing the question.
  DO: Search across line breaks (Python regex with `\s+`) and in generated tables, listings and
      figures too, before claiming that something never appears or was the last occurrence.
  AVOID: Saying "I checked with NumPy" for a check made some other way.
  Example: on 2026-12-24 an item said chapter 2 never cited Appendix D; the generated table
      captions cited it three times. The question had to open with the correction.

- RULE: ONE_QUESTION_PER_ITEM
  DO: One AskUserQuestion per item, in Brazilian Portuguese, waiting for the answer before the next.
      The question stands alone, because the author may see only the dialog:

          Item N de TOTAL: <where it is, by chapter/section name>
          TEXTO ATUAL:     the current words, quoted
          TEXTO NOVO:      the proposed words, in full (or O QUE MUDA, when it is not a rewording)
          POR QUÊ:         what the reader misunderstands today, and the evidence
          O QUE SE PERDE:  what disappears, or "nada"

  DO: 2-4 options: the proposal first, marked "(Recomendado)"; an intermediate one if it is real;
      "Manter como está" last.
  AVOID: Bundling unrelated changes in one item, or listing open decisions at the end of a report.

- RULE: APPLY_ONLY_WHAT_WAS_APPROVED
  DO: Apply the item right after its answer, re-reading the passage first (the author edits the
      files in parallel). The old text must match exactly once.
  DO: When the answer is free text, do what it asks, even if that changes the item. If it needs an
      experiment, look for an existing measurement first; if there is none, ask with the design,
      what it can and cannot show, and the cost. Go on with the other items while it runs.
  DO: Keep a passage the author chose to keep, and do not propose it again in later reviews.
  DO: Generated text (`\tn{}` numbers, tables, figures) changes in its generator, never in its output.
  AVOID: Improving neighbouring text that no item covered. A new finding becomes a new item.

- RULE: KEEP_THE_STATE
  DO: Write the item list (facts verified, answer, applied or not) to a scratchpad file, so that an
      interrupted or compacted session resumes at the right item.

- RULE: CHECK_THE_RESULT
  DO: After the last item: compile; confirm there is no undefined reference and no overfull box;
      search the text of the built PDF for the wording that was removed; look at the image of any
      page whose layout changed; run the number checker.
  DO: Report a failed or skipped check as such.

- RULE: REPORT_IN_A_TABLE
  DO: One row per item: what changed, or that it was kept. Below it, every difference between the
      applied text and the text the author approved, and what is still pending.

- RULE: COMMIT_ONLY_WHEN_ASKED
  DO: Offer commit and push at the end, as a question of its own. Stage only this review's files.
  AVOID: Committing because the previous review was committed.

What the author has tended to decide (a guide for proposals, not a replacement for asking)

| Keeps | Approves |
|---|---|
| complete descriptions, recaps of distant concepts | fixing contradictions and imprecise claims |
| an unused method, when the text says why it was not used | one term per concept, plain names for internal ones |
| the reason for a choice, caveats | removing work history and repetition inside a passage |
| | typed numbers replaced by generated ones |

Thesis specifics
- Files: `documentation/00-thesis/monography/chapters/`. Compile there:
  `latexmk -pdf -interaction=nonstopmode -halt-on-error monografia.tex`.
- Number checker: `software/nn/scripts/pipeline/thesis/thesis_check_text_numbers.sh`.
- `.review-reference/` holds the author's annotated PDF: read-only, never replaced or regenerated.

Checklist for each question
- [ ] Facts confirmed in the source, numbers recomputed?
- [ ] Current text quoted, new text complete, reason and loss stated?
- [ ] Understandable by someone who sees only the dialog?
- [ ] Recommended option first, "Manter como está" last?
