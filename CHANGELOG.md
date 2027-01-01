# Changelog

## 1.2.0, 1 January 2027

- Added the `cohortmirror` package, which applies the evaluation framework to any two cohorts, with a simulated example and a guide.
- Added `scripts/reproduce_tables.py`, which rebuilds the article's result tables, and tests against the printed values.
- Corrected the second matched-size strategy in `Analysis/matched_size_auc.py`. The `independent_folds` option now draws every fold independently; it previously repeated the minimum-reuse allocation with another seed. The regenerated summary gives an attenuation of 1.14 points with a subset range of −0.94 to 2.54 (previously −1.00 to 2.54). The main matched-size result (1.11 points, −0.94 to 2.50) is unchanged.
- Updated Figure 1 and the terminology to match the article.
- Recorded the package versions of the original training runs in `training/requirements.txt`.
- Rewrote the README, reproduction guide, article map and data dictionary.

## 1.1.0, 29 December 2026

- Added the MRI converters, ten training notebooks and two external evaluation notebooks.

## 1.0.0, 29 December 2026

- First release with the analysis code, aggregate results and verification.
