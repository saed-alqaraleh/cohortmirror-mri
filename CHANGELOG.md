# Changelog

## 1.2.0, 1 January 2027

### Framework and reproducibility

- Released the [CohortMirror Python package](cohortmirror/) with a [worked example using synthetic scores](docs/FRAMEWORK.md).
- Added [table generation](scripts/reproduce_tables.py) and [regression tests](tests/test_article_tables.py) for the numerical results reported in the article.
- Documented the [training environment](training/requirements.txt) and linked the article’s tables and figures to their [source data and analysis scripts](docs/PAPER_MAP.md).
- Updated Figure 1, the README, the [reproduction guide](docs/REPRODUCIBILITY.md) and the [data dictionary](docs/DATA_DICTIONARY.md).

### Matched-size sensitivity analysis

The primary analysis was unchanged. With minimum participant reuse across folds, median attenuation was **1.11 percentage points** (central 95% subset range −0.94 to 2.50).

We corrected the [`independent_folds` option](Analysis/matched_size_auc.py) to sample each fold independently. It previously repeated the minimum-reuse procedure with a different seed. Across 20,000 draws, [median attenuation](results/matched_size/summary.csv) was **1.14 percentage points**. The lower endpoint of the central 95% subset range changed from −1.00 to −0.94 percentage points. The upper endpoint remained 2.54.

## 1.1.0, 29 December 2026

- Added the MRI converters, ten training notebooks and two external evaluation notebooks.

## 1.0.0, 29 December 2026

- First release with the analysis code, aggregate results and verification.
