"""CohortMirror: does a benchmark conclusion transfer to an independent cohort?

The package applies the evaluation framework of the accompanying article to a
table of participant-level scores. See docs/FRAMEWORK.md for the input format.
"""
from .framework import (
    fold_auc,
    label_transitions,
    matched_size,
    model_selection,
    paired_intervals,
    read_scores,
    training_effects,
    validate,
)

__all__ = [
    "fold_auc",
    "label_transitions",
    "matched_size",
    "model_selection",
    "paired_intervals",
    "read_scores",
    "training_effects",
    "validate",
]
