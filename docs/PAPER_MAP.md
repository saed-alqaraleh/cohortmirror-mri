# From the article to the files

Settings A and B are source tests in NEUROCON and Tao Wu. Setting C is transfer from NEUROCON to Tao Wu, and D from Tao Wu to NEUROCON. “Tables” stands for `scripts/reproduce_tables.py` and “figures” for `scripts/render_figures.py`. All commands in the last column run from this repository alone.

## Article

| Item | Archived data | Study code | Rebuilt or checked by |
|---|---|---|---|
| Table 1, all-zero and source test slices | Data S8 | `training/preprocessing/`, notebooks | `Analysis/verify.py` (partitions) |
| Table 2, AUC and overlap contrasts | Data S1, S2, `ordered_effects.csv.gz` | `Analysis/bootstrap.py` | tables, `Analysis/verify.py` |
| Table 3, source and external leaders | Data S1, S12 | `Analysis/transfer_checks.py` | tables, `Analysis/transfer_checks.py` |
| Table 4, label transitions | Data S9 | External notebooks | tables, `Analysis/verify.py` |
| Table 5, findings by question | Data S2, S9, S11, S12, `results/matched_size/` | As above | tables |
| Figure 1, framework | Cohort counts | `Analysis/fig1.py` | figures |
| Figure 2, contrasts and matched size | Data S2, `results/matched_size/` | `Analysis/fig2.py` | figures |
| Figure 3, ranking and case–control pairs | Data S2, S11 | `Analysis/fig3.py` | figures |
| Figure 4, label use of 80 models | Data S9 | `Analysis/fig4.py` | figures |
| Figure 5, one model in detail | Data S1, S15 | `Analysis/fig5.py` | figures |
| Section 3.1, attenuation and its interval | Data S14, `ordered_attenuation.csv.gz` | `Analysis/transfer_checks.py` | `Analysis/transfer_checks.py` |
| Section 3.2, architecture margins | Data S10, `ordered_margins.csv.gz` | `Analysis/selection.py` | `Analysis/verify.py` |

## Supporting Information 1

| Item | Archived data | Study code |
|---|---|---|
| Table S1, folds and partitions | Data S8 | Training notebooks |
| Table S2, pooled analysis | Data S3, S4 | `Analysis/sensitivity.py` |
| Table S3, single-label evaluations | Data S1 | External and training notebooks |
| Tables S4 and S5, all evaluations | Data S1 | External and training notebooks |
| Table S6, architecture margins | Data S10 | `Analysis/selection.py` |
| Table S7, case–control pairs | Data S11 | `Analysis/selection.py` |
| Table S8, leaders and matched single-label counts | Data S12, S13 | `Analysis/transfer_checks.py` |
| Table S9, matched evaluation size | `results/matched_size/` | `Analysis/matched_size_auc.py` |

The numbers of the CSV files (Data S1–S15) and of the tables in the PDF (Tables S1–S9) are separate series.
