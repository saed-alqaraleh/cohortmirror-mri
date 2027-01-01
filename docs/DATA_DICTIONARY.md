# Data dictionary

Settings A and B are source tests in NEUROCON and Tao Wu. Setting C is transfer from NEUROCON to Tao Wu, and D from Tao Wu to NEUROCON. AUC and proportions use the unit scale. Columns ending in `_pp` are percentage points.

## Common columns

| Column | Meaning |
|---|---|
| `experiment` | Setting A–D; `A-C` and `B-D` denote source minus external |
| `architecture`, `model` | VGG19, ResNet50V2, Swin-Tiny or ConvNeXt-Tiny |
| `overlap_pct`, `overlap` | Share of source test participants who also contribute training slices, 0 or 100 |
| `source_fold`, `fold` | Source fold of the fitted model, 1–5 |
| `threshold` | Decision threshold chosen on the source validation participants |
| `estimate`, `ci95_low`, `ci95_high` | Point estimate and percentile 95% bootstrap interval |
| `single_class_prediction` | True when one label was assigned to every participant; `all_predicted_class` names it |
| `tn`, `fp`, `fn`, `tp` | Confusion counts of participants at `threshold`, with Parkinson disease as the positive class |

## `Data/`

### S1. Metrics of every evaluation, one row per model and setting

`S1_all_160_original_recomputed_metrics.csv`, 160 rows. `positive_prediction_rate` is the proportion of participants called positive; `n_positive` and `n_negative` are cases and controls.

Columns: `experiment`, `architecture`, `source_fold`, `overlap_pct`, `seed`, `threshold`, `roc_auc`, `accuracy`, `balanced_accuracy`, `sensitivity`, `specificity`, `f1`, `mcc`, `brier`, `pr_auc`, `positive_prediction_rate`, `tn`, `fp`, `fn`, `tp`, `n_patients`, `n_positive`, `n_negative`, `single_class_prediction`, `all_predicted_class`

### S2. Primary overlap contrasts and gap changes

`S2_fold_aware_95ci_all_24_contrasts.csv`, 24 rows. `mean_fold_auc_0` and `mean_fold_auc_100` are mean fold AUCs; `paired_delta` is their difference, or the source minus external difference in the `A-C` and `B-D` rows.

Columns: `experiment`, `architecture`, `mean_fold_auc_0`, `mean_fold_auc_100`, `paired_delta`, `ci95_low`, `ci95_high`, `bootstrap_iterations`, `seed`, `method`

### S3. Pooled analysis by metric

`S3_original_pooled_bootstrap_95ci.csv`, 480 rows. `statistic` is `overlap_0`, `overlap_100` or their difference; `bootstrap_valid` counts draws in which the metric was defined.

Columns: `experiment`, `architecture`, `metric`, `statistic`, `estimate`, `ci95_low`, `ci95_high`, `bootstrap_valid`, `bootstrap_iterations`, `ci_method`

### S4. Pooled analysis, source minus external effect

`S4_original_pooled_within_vs_external_95ci.csv`, 80 rows. `within_experiment` and `external_experiment` are the compared settings.

Columns: `within_experiment`, `external_experiment`, `architecture`, `metric`, `statistic`, `estimate`, `ci95_low`, `ci95_high`, `bootstrap_valid`, `bootstrap_iterations`, `note`

### S5. Paired AUCs by fold

`S5_per_fold_patient_auc_80_pairs.csv`, 80 rows. `delta_auc_100_minus_0` in AUC units, `delta_pp` in percentage points.

Columns: `experiment`, `architecture`, `source_fold`, `auc_overlap_0`, `auc_overlap_100`, `delta_auc_100_minus_0`, `delta_pp`

### S6. Settings of the 80 training runs

`S6_all_80_training_configuration_digest.csv`, 80 rows. `head_*` and `finetune_*` describe the two training stages. `keras_unfreeze_last` applies to VGG19 and ResNet50V2, and the `torch_*` columns to Swin-Tiny and ConvNeXt-Tiny. `donor_fraction` and `donor_cap` limit the slices moved from a test participant to training.

Columns: `experiment`, `model`, `fold`, `overlap`, `seed`, `python`, `torch`, `tensorflow`, `GPU`, `head_epochs`, `finetune_epochs`, `patience`, `head_lr`, `finetune_lr`, `keras_unfreeze_last`, `torch_effective_batch`, `torch_mixed_precision`, `donor_fraction`, `donor_cap`

### S7. Thresholds and fingerprints of the external evaluations

`S7_transfer.csv`, 80 rows. `checkpoint_sha256` and `external_manifest_sha256` identify the weights and the target data; `frozen_inference` records that weights and threshold were unchanged.

Columns: `experiment`, `source_experiment`, `architecture`, `source_fold`, `overlap_pct`, `threshold`, `checkpoint_sha256`, `external_manifest_sha256`, `frozen_inference`

### S8. Partitions of the 80 fits

`S8_partitions.csv`, 80 rows. Participant and slice counts by role and diagnosis, followed by integrity checks. Columns ending in `_overlap` count shared paths, participants or image contents between two partitions.

Columns: `overlap_pct`, `actual_overlap_pct`, `train_subjects`, `validation_subjects`, `test_subjects`, `train_slices`, `validation_slices`, `test_slices`, `train_pd_subjects`, `train_nonpd_subjects`, `validation_pd_subjects`, `validation_nonpd_subjects`, `test_pd_subjects`, `test_nonpd_subjects`, `audit_status`, `path_train_val_overlap`, `path_train_test_overlap`, `path_val_test_overlap`, `subject_train_val_overlap`, `subject_val_test_overlap`, `subject_train_test_overlap`, `expected_train_test_subject_overlap`, `test_subject_identity_set_preserved`, `train_test_overlap_exact_match`, `train_test_content_overlap`, `train_validation_content_overlap`, `validation_test_content_overlap`, `duplicate_training_exclusions`, `qc_exact_black_exclusions`, `qc_policy`, `training_seed`, `experiment`, `fold`, `model`

### S9. Labels at source and externally, one row per model

`S9_transitions.csv`, 80 rows. Suffixes `_source` and `_external` mark the two evaluations.

Columns: `architecture`, `source_fold`, `overlap_pct`, `seed`, `threshold`, `experiment_source`, `roc_auc_source`, `single_class_prediction_source`, `all_predicted_class_source`, `experiment_external`, `roc_auc_external`, `single_class_prediction_external`, `all_predicted_class_external`

### S10. Architecture margins

`S10_architecture_margins.csv`, 84 rows. `first` minus `second` in mean fold AUC. `contrast` is `margin_0`, `margin_100`, `margin_change` or `gap_margin_change` (source minus external change).

Columns: `experiment`, `first`, `second`, `contrast`, `estimate`, `ci95_low`, `ci95_high`, `draws`

### S11. Case–control pairs behind the source ranking

`S11_case_control_pairs.csv`, 48 rows. `pairs` is `within` (one model scored both), `between` (two models) or `pooled`. `credits` is concordant pairs plus half of the ties.

Columns: `experiment`, `architecture`, `overlap_pct`, `pairs`, `total`, `concordant`, `tied`, `credits`

### S12. Source leaders and their external standing

`S12_model_selection.csv`, 4 rows. `external_auc_shortfall` is `highest_external_auc` minus `selected_external_auc`.

Columns: `source`, `external`, `overlap_pct`, `source_leader`, `external_leader`, `source_auc`, `selected_external_auc`, `highest_external_auc`, `external_auc_shortfall`

### S13. Exact single-label probabilities at matched size

`S13_threshold_size_matching.csv`, 80 rows. `sample_cases` and `sample_controls` are the counts of the source fold; `subset_all_pd`, `subset_all_hc` and `subset_single_label` are probabilities over external subsets of that size.

Columns: `source`, `external`, `architecture`, `source_fold`, `overlap_pct`, `sample_cases`, `sample_controls`, `source_single_label`, `external_single_label`, `subset_all_pd`, `subset_all_hc`, `subset_single_label`

### S14. Attenuation of the median absolute contrast

`S14_median_attenuation.csv`, 1 rows. `difference` is `median_source` minus `median_external`; `n_attenuated` counts smaller external contrasts among eight.

Columns: `median_source`, `median_external`, `difference`, `ci95_low`, `ci95_high`, `n_attenuated`, `draws`

### S15. Score bins for Figure 5

`S15_threshold_example_bins.csv`, 16 rows. `reference_pd` is the diagnosis; `count` is the number of participants between `bin_left` and `bin_right`.

Columns: `reference_pd`, `bin_left`, `bin_right`, `count`

## `results/matched_size/`

Strategies: `balanced_minimum_reuse` spreads external participants evenly over the folds, and `independent_folds` draws each fold separately.

### `summary.csv`

2 rows. Median absolute external contrast and its reduction from source, one row per strategy. `q025`, `median` and `q975` are quantiles over 20,000 allocations.

Columns: `strategy`, `repetitions`, `source_median_pp`, `full_external_median_pp`, `matched_external_mean_pp`, `matched_external_q025_pp`, `matched_external_median_pp`, `matched_external_q975_pp`, `reduction_q025_pp`, `reduction_median_pp`, `reduction_q975_pp`, `fraction_positive_reduction`, `fraction_all8`, `mean_attenuated`, `first_half_fraction_positive`, `second_half_fraction_positive`, `first_half_median_pp`, `second_half_median_pp`

### `architecture.csv`

16 rows. Signed and absolute contrasts by direction, architecture and strategy. `matched_signed_mc_se_pp` is the Monte Carlo standard error.

Columns: `strategy`, `direction`, `architecture`, `source_signed_pp`, `full_external_signed_pp`, `matched_signed_mean_pp`, `matched_signed_mc_se_pp`, `matched_absolute_q025_pp`, `matched_absolute_median_pp`, `matched_absolute_q975_pp`, `fraction_attenuated`

### `count_distribution.csv`

18 rows. How often 0–8 of the eight external contrasts were smaller than at source.

Columns: `strategy`, `n_attenuated`, `count`, `fraction`

### `fold_auc_replay.csv`

80 rows. Source and full external AUC of each model, with the case and control counts of its source fold.

Columns: `source`, `external`, `architecture`, `fold`, `overlap_pct`, `source_pd`, `source_hc`, `source_auc`, `external_auc`

### `subset_draws.csv.gz`

40,000 rows. Median contrast, reduction and number of smaller contrasts in every allocation.

Columns: `strategy`, `repetition`, `matched_external_median_pp`, `reduction_pp`, `n_attenuated`

`provenance.json` records the seed, number of repetitions, source fold sizes and the SHA-256 digest of the score table.

## `Analysis/*.csv.gz`

`ordered_effects`, `ordered_margins` and `ordered_attenuation` hold 3,000 bootstrap values per column, each column sorted on its own.
