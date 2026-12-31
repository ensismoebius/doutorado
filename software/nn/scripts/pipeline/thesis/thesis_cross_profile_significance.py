#!/usr/bin/env python3
"""Cross-profile significance tests for the thesis — the Meeting01 SNN-vs-LSTM analog.

Meeting01 reports Cohen's d / t-test / Wilcoxon *within* one run because it trains two
model families in the same process. A thesis run scores exactly one feature set, so the
equivalent comparison is *across profiles*: this script collates each profile's per-fold
metrics and tests each condition against a declared reference.

Data. Each profile declares its run_tag and repeats; its runs write
`e05_<run_tag>[_rep<k>]_metrics.csv`, one row per outer fold. A condition is one profile;
its folds are pooled across its repetitions and keyed by (repetition, fold).

Every choice is declared — nothing has a default:
  --metric      eer | auc | accuracy | f1
  --reference   best (the condition with the best mean: lowest EER, highest otherwise)
                or the run_tag of one profile
  --pairing     paired      Wilcoxon signed-rank on (repetition, fold)-matched values.
                            Refused for any pair whose outer folds are not the same
                            held-out data: the split is fixed by dataset.root,
                            dataset.max_samples, experiment.seed, experiment.repeats,
                            experiment.seed_deterministic, training.k_folds,
                            the CV scheme and classifier.text_mode, so those must
                            be equal (the scheme is included conservatively; a per-fold
                            profile's outer folds are the flat CV's, see outer_cv).
                corrected   Nadeau-Bengio corrected repeated k-fold t-test on the same
                            matched values (paired-split conditions as above). The r x k
                            fold differences are not independent -- the folds of one
                            repetition share their training data and the repetitions
                            reuse every sample -- so the plain t (or Wilcoxon) treats 15
                            correlated values as 15 independent ones and its p is too
                            small. The correction inflates the variance:
                                t = mean(d) / sqrt((1/n + n_test/n_train) * var(d)),
                            n = r*k, df = n - 1 (Nadeau & Bengio, Mach. Learn. 52, 2003;
                            Bouckaert & Frank, PAKDD 2004), with n_test/n_train =
                            1/(k - 1), the speaker share of a k-fold split (both text modes
                            keep the same number of phrases on each side).
                independent Mann-Whitney U, valid for any pair.
  --select      a regular expression the run_tag must match (search, not full match):
                the family of conditions compared. "." takes every profile in the
                directory. Phase 01 holds several experimental sets (grid, controls,
                dysphonia, extractor comparison); each test family is declared.

Refused rather than skipped: a missing metrics file, a file without the metric column, a
non-numeric or non-finite value (closed-set metrics such as accuracy are NaN under the
verification protocol — compare on eer or auc there), more than one feature set in a
run, fewer than two folds or two conditions. Where a statistic does not exist — Wilcoxon
on identical paired values, Cohen's d with zero pooled variance — the row says so in
`note` and leaves the number empty instead of writing a stand-in (p = 1, d = 0).

Multiplicity. Every condition is compared with the same reference, so the comparisons
are one family: `p_holm` is the Holm-Bonferroni adjusted p over the comparisons that have
a test (a row with no test is not part of the family), and `significant_0.05` reads
`p_holm`, not the raw `p_value`. Holm controls the family-wise error without assuming
independence between the comparisons (they share the reference, so they are not
independent). It does not undo selection: with `--reference best` the reference was
picked from the same data, which biases every comparison towards a difference — name a
reference fixed in advance (`--reference <run_tag>`) for a confirmatory reading.

Usage:
    python3 scripts/pipeline/thesis/thesis_cross_profile_significance.py \
        --profiles-dir src/experiments/thesis/profiles/phase01 \
        --results-dir  results/thesis/phase01 \
        --select '^e05_p01_dsnn_.*_flat_std$' \
        --metric eer --reference e05_p01_dsnn_eegpron_dep_flat_std --pairing corrected \
        --out results/thesis/phase01/cross_profile_significance.csv
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "lib")))
import thesis_parameters as _tp  # noqa: E402

_ALPHA = _tp.load().get("report.statistics.alpha")

try:
    import numpy as np
    from scipy import stats
except ImportError as exc:  # pragma: no cover - environment guard
    sys.exit(
        f"missing dependency ({exc}). This script needs numpy + scipy.\n"
        "Run it with the system interpreter (python3), which has both, or "
        "`pip install scipy` into the venv."
    )

# Which direction is "better", used by --reference best.
LOWER_IS_BETTER = {"eer"}
METRICS = ("eer", "auc", "accuracy", "f1")

# The declared keys that fix which samples outer fold i holds out (GroupKFoldPolicy seeded
# by experiment.seed over the dataset's samples, after the text_mode split). The CV scheme is
# compared through outer_cv() below, not as a key.
SPLIT_KEYS = (
    ("dataset", "root"), ("dataset", "max_samples"),
    ("experiment", "seed"), ("experiment", "seed_rule"), ("experiment", "repeats"),
    ("experiment", "seed_deterministic"),
    ("training", "k_folds"),
    ("classifier", "text_mode"),
)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from parameter_decisions import DecisionError, LEGACY_SEED_RULE, KNOWN_SEED_RULES, require_run_of_profile  # noqa: E402


def outer_cv(prof):
    """The outer split's scheme. A fixed profile declares training.nested_cv (compared
    conservatively: nested and flat are kept apart). A per-fold profile (selection.enabled)
    declares none -- the selection owns the inner level -- and its outer folds are by
    construction the flat CV's (outer_fold_rows in ThesisPerFold.hpp: "the same split, so the
    two protocols are compared fold by fold"), so it compares as "flat"."""
    if prof["selection"]["enabled"]:
        return "flat"
    return "nested" if prof["training"]["nested_cv"] else "flat"


def fail(msg):
    sys.exit(f"[cross-sig] {msg}")


def split_signature(prof):
    """The split-defining keys; seed_deterministic exists only for repeats > 1."""
    sig = {}
    for block, key in SPLIT_KEYS:
        if block == "experiment" and key == "seed_deterministic" and prof["experiment"]["repeats"] == 1:
            continue
        if block == "experiment" and key == "seed_rule":
            rule = prof["experiment"].get("seed_rule", LEGACY_SEED_RULE)
            if rule not in KNOWN_SEED_RULES:
                fail(f"experiment.seed_rule {rule!r} is unknown (expected one of {KNOWN_SEED_RULES})")
            sig[f"{block}.{key}"] = rule
            continue
        sig[f"{block}.{key}"] = prof[block][key]
    sig["outer_cv"] = outer_cv(prof)
    return sig


def metric_files(results_dir, prof):
    """(repetition, path) of each metrics file the profile declares."""
    tag = prof["experiment"]["run_tag"]
    repeats = prof["experiment"]["repeats"]
    if repeats == 1:
        return [(0, os.path.join(results_dir, f"e05_{tag}_metrics.csv"))]
    return [(k, os.path.join(results_dir, f"e05_{tag}_rep{k}_metrics.csv")) for k in range(repeats)]


def read_condition(results_dir, prof, metric):
    """{(repetition, fold): value} for one profile. Refuses anything it cannot read exactly."""
    values = {}
    for rep, path in metric_files(results_dir, prof):
        if not os.path.isfile(path):
            fail(f"{path} is missing: run this profile (all {prof['experiment']['repeats']} "
                 f"repetitions) first")
        summary = path.removesuffix("_metrics.csv") + "_summary.json"
        if not os.path.isfile(summary):
            fail(f"{summary} is missing: it says with which configuration {os.path.basename(path)} was made")
        try:
            require_run_of_profile(summary, prof)
        except DecisionError as e:
            fail(str(e))
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or metric not in reader.fieldnames:
                fail(f"{path}: no {metric!r} column")
            rows = list(reader)
        sets = {r["feature_set"] for r in rows}
        if len(sets) != 1:
            fail(f"{path}: {len(sets)} feature sets {sorted(sets)}; a thesis run classifies "
                 f"exactly one")
        if metric in ("eer", "auc"):  # the two files of one run say the same; an old one beside a new one does not
            with open(summary, encoding="utf-8") as fh:
                said = json.load(fh)["results"][0][f"mean_{metric}"]
            here = sum(float(r[metric]) for r in rows) / len(rows)
            if not abs(here - said) <= 1e-5:
                fail(f"{path}: mean {metric} {here:.6f}, and {os.path.basename(summary)} says {said:.6f}: they are of two runs")
        for r in rows:
            try:
                v = float(r[metric])
            except (TypeError, ValueError):
                fail(f"{path}: fold {r['fold']}: {metric} = {r[metric]!r} is not a number")
            if not math.isfinite(v):
                fail(f"{path}: fold {r['fold']}: {metric} = {v}. Closed-set metrics are NaN "
                     f"under the verification protocol; compare on eer or auc.")
            key = (rep, int(r["fold"]))
            if key in values:
                fail(f"{path}: fold {r['fold']} appears twice")
            values[key] = v
    if len(values) < 2:
        fail(f"{prof['experiment']['run_tag']}: {len(values)} fold value(s); a comparison "
             f"needs at least 2")
    return values


def cohens_d(a, b):
    """(d, note): effect size of a vs b with pooled SD; None with a note when undefined."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    # Constant groups: tested on the values themselves, because var() of a constant float
    # array can come out ~1e-34 instead of 0 and would turn 0/0 into a confident 0.0.
    if np.ptp(a) == 0.0 and np.ptp(b) == 0.0:
        return None, "cohens_d undefined: zero pooled variance"
    sp2 = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    return float((a.mean() - b.mean()) / math.sqrt(sp2)), ""


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, {key: p} -> {key: p_adj}.

    Sorted ascending, the i-th smallest p (0-based) is multiplied by (m - i), capped at 1,
    and made monotone with a running max, so a larger raw p never gets a smaller adjusted p.
    Same procedure as meeting01's 04_meeting01_significance_tests.py.
    """
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[key] = running
    return adjusted


def corrected_t(c, r, k):
    """Nadeau-Bengio corrected repeated k-fold t-test of c - r (matched arrays)."""
    d = c - r
    n = d.size
    var = float(np.var(d, ddof=1))
    if var == 0.0:
        return None, "no test: the fold differences have zero variance"
    t = float(np.mean(d)) / math.sqrt((1.0 / n + 1.0 / (k - 1)) * var)
    return finite_p(2.0 * stats.t.sf(abs(t), df=n - 1), "corrected t"), ""


def compare(ref, cur, pairing, k_folds):
    """(test, p or None, d or None, note) for cur vs ref, both {(rep, fold): value}."""
    if pairing == "corrected":
        keys = sorted(ref)
        r = np.asarray([ref[k] for k in keys], float)
        c = np.asarray([cur[k] for k in keys], float)
        d, note = cohens_d(c, r)
        p, why = corrected_t(c, r, k_folds)
        return "corrected-t(paired)", p, d, join_notes(note, why)
    if pairing == "paired":
        keys = sorted(ref)
        if len({rep for rep, _ in keys}) > 1:
            fail("--pairing paired treats repeated k-fold splits as independent; use --pairing corrected")
        r = np.asarray([ref[k] for k in keys], float)
        c = np.asarray([cur[k] for k in keys], float)
        d, note = cohens_d(c, r)
        if np.array_equal(r, c):
            return "wilcoxon(paired)", None, d, join_notes(note, "no test: identical paired values")
        _, p = stats.wilcoxon(c, r)
        return "wilcoxon(paired)", finite_p(p, "wilcoxon"), d, note
    r = np.asarray(list(ref.values()), float)
    c = np.asarray(list(cur.values()), float)
    d, note = cohens_d(c, r)
    # Decided on the data, not on scipy's answer: with every pooled value tied the rank
    # statistic has zero variance, and scipy versions disagree on what to return for it
    # (1.18 gives NaN, Ubuntu's 1.11 gives p = 1.0, a stand-in that would pass as a result).
    if np.ptp(np.concatenate([c, r])) == 0.0:
        return "mannwhitneyu(indep)", None, d, join_notes(note, "no test: all values tied")
    _, p = stats.mannwhitneyu(c, r, alternative="two-sided")
    return "mannwhitneyu(indep)", finite_p(p, "mannwhitneyu"), d, note


def join_notes(*notes):
    return "; ".join(x for x in notes if x)


def finite_p(p, test):
    """The p-value as a float; a non-finite one is refused, since the undefined cases are
    caught before the test runs and anything left is unexplained."""
    p = float(p)
    if not math.isfinite(p):
        sys.exit(f"error: {test} returned p = {p} on data the script considered testable")
    return p


def main() -> int:
    import pathlib as _dm_pl, sys as _dm_sys
    _dm_lib = str(_dm_pl.Path(__file__).resolve().parents[2] / 'lib')
    if _dm_lib not in _dm_sys.path:
        _dm_sys.path.insert(0, _dm_lib)
    import derived_manifest as _dm
    _dm.track()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles-dir", required=True, action="append",
                    help="Directory holding profile JSONs (may be repeated when comparing across phases).")
    ap.add_argument("--results-dir", required=True, action="append",
                    help="Directory holding the profiles' e05_<run_tag>[_rep<k>]_metrics.csv (may be repeated).")
    ap.add_argument("--metric", required=True, choices=METRICS)
    ap.add_argument("--reference", required=True,
                    help="'best' (best mean of --metric) or the run_tag of one profile.")
    ap.add_argument("--pairing", required=True, choices=["paired", "corrected", "independent"])
    ap.add_argument("--select", required=True,
                    help="Regex the run_tag must match: the family compared ('.' = all).")
    ap.add_argument("--out", help="Also write the comparison table to this CSV.")
    args = ap.parse_args()

    paths = sorted(p for d in args.profiles_dir for p in glob.glob(os.path.join(d, "*.json")))
    if len(paths) < 2:
        fail(f"{len(paths)} profile(s) in {args.profiles_dir}; a comparison needs at least 2")
    profiles = {}
    for path in paths:
        with open(path) as fh:
            prof = json.load(fh)
        tag = prof["experiment"]["run_tag"]
        if tag in profiles:
            fail(f"run_tag {tag!r} is declared by two profiles")
        if re.search(args.select, tag):
            profiles[tag] = prof
    if len(profiles) < 2:
        fail(f"--select {args.select!r} keeps {len(profiles)} profile(s); a comparison needs 2")

    def _read_from_dirs(prof):
        tag = prof["experiment"]["run_tag"]
        for rd in args.results_dir:
            if glob.glob(os.path.join(rd, f"e05_{tag}*_metrics.csv")):
                return read_condition(rd, prof, args.metric)
        return read_condition(args.results_dir[0], prof, args.metric)

    conds = {tag: _read_from_dirs(prof) for tag, prof in profiles.items()}

    lower = args.metric in LOWER_IS_BETTER

    def mean_of(c):
        return float(np.mean(list(conds[c].values())))

    ranked = sorted(conds, key=mean_of, reverse=not lower)
    if args.reference == "best":
        ref = ranked[0]
    elif args.reference in conds:
        ref = args.reference
    else:
        fail(f"--reference {args.reference!r} is neither 'best' nor a profile run_tag: "
             f"{sorted(conds)}")

    if args.pairing in ("paired", "corrected"):
        ref_sig = split_signature(profiles[ref])
        for c in ranked:
            diff = {k: (ref_sig[k], v) for k, v in split_signature(profiles[c]).items()
                    if ref_sig[k] != v}
            if diff:
                fail(f"--pairing {args.pairing}: {c} and the reference {ref} do not hold out the same "
                     f"folds ({', '.join(f'{k}: {a!r} vs {b!r}' for k, (a, b) in diff.items())}). "
                     f"Use --pairing independent, or compare profiles that share the split.")
            if set(conds[c]) != set(conds[ref]):
                fail(f"--pairing {args.pairing}: {c} and {ref} have different (repetition, fold) sets")

    arrow = "lower=better" if lower else "higher=better"
    print(f"\n=== Thesis cross-profile significance on '{args.metric}' ({arrow}) ===")
    print(f"conditions: {len(conds)}   reference: {ref} ({args.reference})   "
          f"pairing: {args.pairing}\n")
    print(f"{'rank':>4}  {'condition':<44} {'folds':>5} {'mean':>9} {'std':>9}")
    for i, c in enumerate(ranked, 1):
        vals = np.asarray(list(conds[c].values()), float)
        tag = " (ref)" if c == ref else ""
        print(f"{i:>4}  {c[:44]:<44} {len(vals):>5} {vals.mean():>9.4f} "
              f"{vals.std(ddof=1):>9.4f}{tag}")

    def fmt(x, spec):
        return "—" if x is None else format(x, spec)

    k_folds = profiles[ref]["training"]["k_folds"]
    tested = {c: compare(conds[ref], conds[c], args.pairing, k_folds) for c in ranked if c != ref}
    p_holm = holm({c: p for c, (_, p, _, _) in tested.items() if p is not None})

    rows = []
    print(f"\n{'condition':<44} {'Δmean':>9} {'cohens_d':>9} {'p':>10} {'p_holm':>10}  test")
    for c, (test, p, d, note) in tested.items():
        dmean = mean_of(c) - mean_of(ref)
        ph = p_holm.get(c)
        star = "  *" if (ph is not None and ph < _ALPHA) else ""
        print(f"{c[:44]:<44} {dmean:>9.4f} {fmt(d, '9.3f'):>9} {fmt(p, '10.4g'):>10} "
              f"{fmt(ph, '10.4g'):>10}  {test}{star}{'  [' + note + ']' if note else ''}")
        rows.append({
            "reference": ref, "condition": c, "metric": args.metric, "pairing": args.pairing,
            "n_folds_ref": len(conds[ref]), "n_folds_cond": len(conds[c]),
            "mean_ref": mean_of(ref), "mean_cond": mean_of(c), "delta_mean": dmean,
            "cohens_d": "" if d is None else d, "p_value": "" if p is None else p,
            "p_holm": "" if ph is None else ph, "holm_family_size": len(p_holm),
            "test": test, "significant_0.05": "" if ph is None else int(ph < _ALPHA),
            "note": note,
        })

    print(f"\n  * p_holm < {_ALPHA} (Holm over the {len(p_holm)} tested comparisons).  "
          f"Δmean = condition − reference.  cohens_d > 0 ⇒ condition's {args.metric} is "
          f"larger than the reference's.")
    if args.reference == "best":
        print("  The reference was selected as the best of these same data (--reference best): "
              "every comparison is biased towards a difference. Name a reference fixed in "
              "advance for a confirmatory reading.")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[cross-sig] wrote {len(rows)} comparison rows -> {args.out}")
        _rdirs = args.results_dir if isinstance(args.results_dir, list) else [args.results_dir]
        _dm.record(f"sig_{_dm_pl.Path(_rdirs[0]).name}_{_dm_pl.Path(args.out).stem}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
