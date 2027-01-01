# CohortMirror
### Transferability of Model Selection and Decision Thresholds Across Parkinson Disease MRI Cohorts

**Saed Alqaraleh and Baraa Alsyed Ahmad**

[![Verification](https://github.com/saed-alqaraleh/cohortmirror-mri/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/cohortmirror-mri/actions/workflows/verify.yml) [![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)](requirements.txt) [![Software: MIT](https://img.shields.io/badge/software-MIT-blue)](LICENSE)

**Would the same architecture have been selected in a different cohort?** Testing the selected model alone leaves that question open. CohortMirror evaluates every candidate on the same independent participants, keeping each model’s weights and decision threshold fixed. The cohorts then exchange roles.

[Run the analysis](#quick-start) · [Use your own scores](docs/FRAMEWORK.md) · [Find a table or figure](docs/PAPER_MAP.md) · [Train the models](training/README.md) · [Cite the software](CITATION.cff)

![Two cohorts exchange roles. Paired training at 0% and 100% subject overlap gives 80 fitted models and 160 evaluations, summarized by training effect, model selection and decision threshold.](assets/cohortmirror-framework.svg)

## What changed on transfer?

The study compared VGG19, ResNet50V2, Swin-Tiny and ConvNeXt-Tiny in NEUROCON (43 participants) and Tao Wu (40 participants). Five participant-level folds and two training conditions produced **80 fitted models and 160 evaluations**. Paired fits used identical source test images and equal training slice counts within each diagnosis.

### Architecture selection

Under subject-disjoint training, **both source leaders ranked third of four externally**. The table reports mean fold area under the receiver operating characteristic curve (AUC). Shortfall is the difference between the highest observed external AUC and the external AUC of the source leader.

| Source → external cohort | Source leader | Source AUC | External AUC | External leader | External AUC of leader | Shortfall |
|---|---|---:|---:|---|---:|---:|
| NEUROCON → Tao Wu | VGG19 | 0.8122 | 0.5215 | ResNet50V2 | 0.6325 | 11.10 pp |
| Tao Wu → NEUROCON | ResNet50V2 | 0.7250 | 0.4819 | VGG19 | 0.5449 | 6.30 pp |

[All four comparisons](Data/S12_model_selection.csv) · pp denotes percentage points. Across both overlap conditions, the source and external leaders agreed in one of four comparisons.

### Training effects and decision thresholds

| Question | Evidence | Data |
|---|---|---|
| Did the training effect persist? | Moving from 0% to 100% training–test subject overlap increased source AUC in seven of eight comparisons. All eight external contrasts were smaller in absolute magnitude and their 95% intervals included zero. | [Paired contrasts](Data/S2_fold_aware_95ci_all_24_contrasts.csv) |
| How much did evaluation size matter? | Matching case and control counts reduced the gap in median absolute effects by 64%, from 3.09 to 1.11 pp (central 95% subset range −0.94 to 2.50 pp), with predictions held fixed. | [Matched subsets](results/matched_size/summary.csv) |
| Did the threshold still assign both labels? | Of 60 models assigning both labels at source, 12 assigned one label externally, six per training condition. One model correctly ordered 299 of 400 external case–control pairs (AUC 0.7475) while classifying all 40 participants as having Parkinson disease. | [Transitions](Data/S9_transitions.csv) · [Example](Data/S15_threshold_example_bins.csv) |

Mean fold AUC ranged from 0.48 to 0.87 at source and 0.43 to 0.63 externally. Bootstrap intervals are conditional on the fitted models and partitions. External rankings describe these cohorts. A model selected or recalibrated using these results requires evaluation in a further independent cohort.

## Quick start

The commands below need Python 3.12 and run on a CPU, without MRI data.

```sh
git clone https://github.com/saed-alqaraleh/cohortmirror-mri.git
cd cohortmirror-mri
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python scripts/verify.py` | Checks file integrity and recomputes the contrasts, intervals, shortfalls, label transitions and matched-size summaries |
| `python scripts/reproduce_tables.py` | Rebuilds article Tables 2–4, Tables S8b and S9a and the abstract numbers in `outputs/tables` |
| `python scripts/render_figures.py` | Draws article Figures 1–5 in `outputs/figures` |
| `python -m unittest discover -s tests` | Runs the test suite |

## Apply CohortMirror to your own models

The package needs one table of participant-level scores. Inference on both cohorts is enough; nothing is retrained. A simulated table shows the format:

```sh
python examples/make_synthetic_scores.py outputs/example/scores.csv
python -m cohortmirror outputs/example/scores.csv --out outputs/example/results
```

The output contains the paired training effects with bootstrap intervals, the external rank and shortfall of each source leader, the label transitions at the unchanged threshold and the effect sizes at matched evaluation size. The training factor can be any choice with two conditions, such as augmentation, slice selection or harmonization. [docs/FRAMEWORK.md](docs/FRAMEWORK.md) describes the input columns, the Python functions and the statistics.

## Reproduce the study

| Stage | Code | Input |
|---|---|---|
| 1. Prepare the MRI slices | [`training/preprocessing/`](training/preprocessing) | NEUROCON and Tao Wu T1-weighted MRI from [INDI](https://fcon_1000.projects.nitrc.org/indi/retro/parkinsons.html) |
| 2. Train 80 source models | [`training/neurocon/`](training/neurocon), [`training/tao_wu/`](training/tao_wu) | Stage 1, CUDA GPU |
| 3. Evaluate all models externally | [`training/external/`](training/external) | Stages 1 and 2, CUDA GPU |
| 4. Resample participants | [`Analysis/`](Analysis) | Participant-level score table |
| 5. Verify results, tables and figures | [`scripts/`](scripts) | Included in this repository |

Stage 5 runs immediately. Stages 1–3 start from MRI obtained from INDI under its data use terms and are described in [training/README.md](training/README.md). Stage 4 uses the linked participant-level scores, which are not part of the public materials; its aggregate output is included in full. [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) gives the commands, seeds and expected outputs.

## Research materials

[Reproduction guide](docs/REPRODUCIBILITY.md) · [Data dictionary](docs/DATA_DICTIONARY.md) · [Data access and rights](docs/DATA.md) · [Version history](CHANGELOG.md)

## Citation and license

Alqaraleh S, Ahmad BA. *CohortMirror: Transferability of Model Selection and Decision Thresholds Across Parkinson Disease MRI Cohorts*. Research software and aggregate results, version 1.2.0 (2027). [BibTeX](CITATION.bib) · [Citation File Format](CITATION.cff)

The [MIT License](LICENSE) covers the original software and its documentation. MRI data, participant-level scores and numerical results are outside the software license.

For questions about the methods or code, use [GitHub Issues](https://github.com/saed-alqaraleh/cohortmirror-mri/issues). Please use synthetic examples and omit participant information.
