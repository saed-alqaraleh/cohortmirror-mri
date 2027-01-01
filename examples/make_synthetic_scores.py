"""Write a simulated score table in the CohortMirror input format.

Every participant and score is generated from random numbers. The table shows
how the framework runs and carries no information about the study cohorts.

    python examples/make_synthetic_scores.py outputs/example/scores.csv
    python -m cohortmirror outputs/example/scores.csv --out outputs/example/results
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

COHORTS = {"cohort_1": (25, 20), "cohort_2": (20, 20)}
CANDIDATES = {"model_a": 0.9, "model_b": 0.7, "model_c": 0.5}
FOLDS = 5


def simulate(seed=2026):
    rng = np.random.default_rng(seed)
    people = {}
    for name, (cases, controls) in COHORTS.items():
        label = np.r_[np.ones(cases, int), np.zeros(controls, int)]
        people[name] = pd.DataFrame({
            "participant": [f"{name}_{i:03d}" for i in range(len(label))], "label": label,
            "fold": np.r_[np.arange(cases), np.arange(controls)] % FOLDS + 1,
            "trait": rng.normal(size=len(label))})
    rows = []
    for source in COHORTS:
        for candidate, signal in CANDIDATES.items():
            for fold in range(1, FOLDS + 1):
                for condition in ("disjoint", "overlap"):
                    threshold = round(float(rng.uniform(0.42, 0.58)), 3)
                    for test, table in people.items():
                        g = table[table.fold == fold] if test == source else table
                        gain = signal + (0.5 if condition == "overlap" else 0) if test == source else 0.3 * signal
                        shift = 0 if test == source else rng.normal(0, 0.8)
                        x = gain * (g.label - 0.5) + 0.5 * g.trait + shift + rng.normal(0, 0.6, len(g))
                        rows.append(pd.DataFrame({
                            "source_cohort": source, "test_cohort": test, "candidate": candidate,
                            "condition": condition, "fold": fold, "participant": g.participant,
                            "label": g.label, "score": 1 / (1 + np.exp(-x)), "threshold": threshold}))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python examples/make_synthetic_scores.py OUTPUT.csv")
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    table = simulate()
    table.to_csv(path, index=False)
    print(f"Wrote {len(table)} simulated scores to {path}")
