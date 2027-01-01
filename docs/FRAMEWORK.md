# The CohortMirror framework

CohortMirror takes a fixed set of fitted models and asks whether the conclusions drawn from them at source hold in another cohort. Algorithm 1 in Supporting Information 1 of the article gives the full protocol, including training. The `cohortmirror` package covers the evaluation steps (6–8).

## Design

1. Two cohorts serve once as source and once as external target.
2. Each candidate is trained in two conditions, in the same participant-level folds and with the same source test images.
3. Each model scores its source test fold and every participant of the other cohort, with unchanged weights and threshold.

## Input

One CSV row per fitted model and tested participant.

| Column | Meaning |
|---|---|
| `source_cohort` | Cohort in which the model was trained |
| `test_cohort` | Cohort of the tested participant; equal to `source_cohort` for the source evaluation |
| `candidate` | Architecture or model name |
| `condition` | Training condition, two values |
| `fold` | Source fold of the model |
| `participant` | Participant key, the same in all rows of that person |
| `label` | 1 for a case, 0 for a control |
| `score` | Participant-level score; higher values indicate a case |
| `threshold` | Threshold of the model, chosen on source validation data |

The package checks that the table is paired, reciprocal and complete before computing anything. Each source participant must be tested in exactly one fold.

## Command line

```sh
python -m cohortmirror scores.csv --out results --baseline disjoint --seed 1
```

`--baseline` names the reference condition. `--bootstrap` and `--subsets` set the number of participant draws (default 3,000) and external subsets (default 20,000).

| Output file | Content |
|---|---|
| `fold_auc.csv` | AUC of every model at source and externally |
| `training_effects.csv` | Contrast Δ at source and externally and gap change Γ, with 95% intervals |
| `model_selection.csv` | Source leader, its external rank, external leader and shortfall |
| `label_transitions.csv`, `label_transition_counts.csv` | One or both labels assigned at source and externally |
| `matched_size_summary.csv`, `matched_size_contrasts.csv` | Absolute and signed contrasts at the case and control counts of the source folds |

## Python

```python
import cohortmirror as cm

scores = cm.read_scores("scores.csv")
cm.training_effects(scores, baseline="disjoint")
cm.paired_intervals(scores, baseline="disjoint", draws=3000, seed=1)
cm.model_selection(scores)
cm.label_transitions(scores)
summary, contrasts = cm.matched_size(scores, baseline="disjoint", seed=1)
```

## Statistics

- **Mean fold AUC** averages the AUC of the folds, so each case–control pair is scored by a single model. Ties count one half.
- **Δ** is the mean fold AUC in the second condition minus that in the baseline. **Γ** is Δ at source minus Δ externally.
- **Shortfall** is the highest external AUC among the candidates minus the external AUC of the source leader. It is descriptive, because the comparator is found in the same external data.
- **Paired intervals** resample participants within cohort, fold and diagnosis. A sampled participant keeps all scores, which preserves the dependence between comparisons. The intervals are conditional on the fitted models and partitions.
- **Matched evaluation size** redraws the external cohort at the case and control counts of each source fold. With `reuse="minimum"`, participants are spread as evenly as possible over the folds. With `reuse="independent"`, each fold is drawn separately. The expected signed contrast is unchanged, whereas the expected absolute contrast can only stay equal or rise.

Given the participant-level scores of the study and its seeds, the package returns the 24 contrasts and intervals of Data S2, the selection results of Data S12, the label transitions of Data S9 and the matched-size summaries in `results/matched_size`.
