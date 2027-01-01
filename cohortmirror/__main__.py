"""Apply CohortMirror to a score table: python -m cohortmirror scores.csv --out results"""
import argparse
from pathlib import Path

from . import framework as p


def main():
    ap = argparse.ArgumentParser(prog="python -m cohortmirror", description=__doc__)
    ap.add_argument("scores", type=Path, help="participant-level scores, see docs/FRAMEWORK.md")
    ap.add_argument("--out", type=Path, required=True, help="folder for the result tables")
    ap.add_argument("--baseline", help="training condition used as reference (default: first in sorted order)")
    ap.add_argument("--bootstrap", type=int, default=3000)
    ap.add_argument("--subsets", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    scores = p.read_scores(args.scores)
    baseline = args.baseline
    if baseline is not None:
        match = [c for c in scores.condition.unique() if str(c) == baseline]
        if not match:
            ap.error(f"condition {baseline!r} is not in the table")
        baseline = match[0]
    transitions = p.label_transitions(scores)
    summary, detail = p.matched_size(scores, baseline, args.subsets, args.seed)
    tables = {
        "fold_auc": p.fold_auc(scores),
        "training_effects": p.paired_intervals(scores, baseline, args.bootstrap, args.seed),
        "model_selection": p.model_selection(scores),
        "label_transitions": transitions,
        "label_transition_counts": transitions.groupby(
            ["source_cohort", "condition", "transition"]).size().rename("models").reset_index(),
        "matched_size_summary": summary,
        "matched_size_contrasts": detail,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    for title, name in (("Training effect", "training_effects"), ("Model selection", "model_selection"),
                        ("Decision threshold", "label_transition_counts"),
                        ("Matched evaluation size", "matched_size_summary")):
        print(f"\n{title}\n{tables[name].round(4).to_string(index=False)}")
    print(f"\nWrote {len(tables)} tables to {args.out}")


if __name__ == "__main__":
    main()
