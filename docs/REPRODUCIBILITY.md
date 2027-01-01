# Reproducing the study

The work has two environments. Training and external evaluation used Python 3.13 with a CUDA GPU ([training/README.md](../training/README.md)). Everything on this page runs on a CPU with Python 3.12 and the versions pinned in [requirements.txt](../requirements.txt). Figures use Arial or Liberation Sans.

## Verify the results

Run these commands from the repository root.

    python scripts/verify.py
    python scripts/reproduce_tables.py
    python scripts/render_figures.py
    python -m unittest discover -s tests -v

`scripts/verify.py` compares every file with SHA256SUMS.txt and then runs the three checks below, each of which can also be run alone.

| Script | What it checks |
|---|---|
| `Analysis/verify.py` | Reconstructs the 16 overlap contrasts and eight gap changes from Data S1 and compares their intervals with Data S2. Checks fold comparisons, confusion-based metrics, partition counts, transferred thresholds, label transitions, the arithmetic of S3–S4, all 84 margin estimates in S10 and the 48 pair counts in S11. |
| `Analysis/transfer_checks.py` | Recomputes the shortfalls in S12, the matched-size label probabilities in S13, the attenuation and interval in S14 and the score bins in S15. |
| `Analysis/verify_matched_size.py` | Checks both sets of 20,000 allocations, their summaries and all 160 AUCs. |

The files `ordered_effects.csv.gz` (24 columns) and `ordered_margins.csv.gz` (84 columns) contain 3,000 bootstrap values per column in AUC units. Paired contrasts were formed first, and each column was then sorted on its own. For example, `A-C_VGG19` holds the source change minus the external change. New contrasts need the paired draws and cannot be formed by subtracting sorted columns.

## Read the data files

The [article map](PAPER_MAP.md) links every table and figure to its data, and the [data dictionary](DATA_DICTIONARY.md) defines the columns.

A and B denote source testing in NEUROCON and Tao Wu. C transfers from NEUROCON to Tao Wu. D transfers from Tao Wu to NEUROCON. Data S1–S9 are described in Supporting Information 1, Section S3. CSV file numbers and PDF table numbers refer to separate series.

Data S10 gives the six architecture comparisons in each setting. Subtract the second architecture’s mean fold AUC from the first’s at 0% and 100% overlap. The change is the latter margin minus the former. Table S6a uses these 72 estimates. Each of the 12 additional gap_margin_change rows subtracts the external margin change from the source margin change (Table S6b). Multiply by 100 for percentage points. Data S11 counts case–control pairs in A and B, grouping the pairs according to whether one fitted checkpoint supplied both scores or different checkpoints supplied them. Each tie counts as half a concordant pair (Table S7).

Data S12 gives the external AUC shortfall of each source leader relative to the best observed external architecture in that arm. Data S13 contains exact one-label probabilities for target subsets matched to each source fold’s diagnosis counts. Data S14 reports the difference between the two medians of the absolute AUC contrasts. Its interval is verified from ordered_attenuation.csv.gz. Data S15 gives diagnosis-stratified score bins for Fig. 5. Use transfer_checks.py to verify these outputs.

## Rebuild the artwork

The scripts fig1.py to fig5.py share figstyle.py and write SVG, PDF, EPS and PNG files to the selected output directory. Set the environment variable CM_OUT to write to another folder. Fig. 1 is a schematic with the true participant counts. Fig. 2 uses S2 and the matched-size results, Fig. 3 uses S2 and S11, and Fig. 4 uses S9. Fig. 5 uses the ResNet50V2 fold 2, 0% entries in A and C from S1 and the target score bins in S15. All panels were drawn for this study from aggregate data and do not require MRI illustrations.

## Full resampling with authorized source records

Participant-level replay uses the authors’ score table, patient_predictions_all.csv, which is distinct from aggregate Data S1 and is not part of this package. The original MRI release is available at https://fcon_1000.projects.nitrc.org/indi/retro/parkinsons.html under the terms stated by the provider and does not contain the scores of the fitted models. The instructions below describe resampling for users who have access to the score table.

Run each script from an empty working directory, passing the path to the authorized source table. The selection script runs bootstrap.py internally and writes a fresh copy of its outputs.

    python /path/to/Analysis/bootstrap.py /path/to/patient_predictions_all.csv
    python /path/to/Analysis/sensitivity.py /path/to/patient_predictions_all.csv
    python /path/to/Analysis/selection.py /path/to/patient_predictions_all.csv
    python /path/to/Analysis/transfer_checks.py --predictions /path/to/patient_predictions_all.csv

The primary and exploratory scripts require experiment (A–D), architecture (VGG19, ResNet50V2, Swin-Tiny, ConvNeXt-Tiny), overlap_pct (0 or 100), source_fold (1–5), subject_id (a stable cohort-specific key shared by A/D or B/C), class_label (0 or 1) and probability (patient mean in [0,1]). The sensitivity script additionally uses source_validation_threshold and predicted_label. The original prediction table has 3,984 rows and 83 unique identifiers. Preserve original lexical key order for exact primary replay and original file row order for the secondary draws. Replacing identifiers with random codes can change a seeded resample even when pairing is intact.

The primary script writes independent_fold_aware_auc_95ci.csv and ordered_effects.csv.gz. Compare the former with Data S2 after sorting on experiment and architecture. Its seed column records the base seed 20261201. The Tao Wu stream uses this value plus one. The secondary script writes sensitivity_estimates.csv and sensitivity_contrasts.csv for comparison with S3 and S4. It uses seed 20261129 and 1,000 draws. Its within-cohort calculations pool out-of-fold decisions and scores. The threshold remains fold-specific for each patient. These sensitivity intervals apply to the pooled analysis.

S6 retains the original inactive configuration values for traceability. For TorchVision models ignore keras_unfreeze_last. For Keras models ignore TorchVision fields. All fold indices in the submitted CSV files are one-based. The model selection and preprocessing settings appear in the article and supplementary methods. S7 records fingerprints of source weights.

The exploratory script writes S10_architecture_margins.csv, S11_case_control_pairs.csv and ordered_margins.csv.gz. It uses the primary bootstrap resamples before sorting, preserving the participant pairing. The pair counts use original predictions without resampling. The conditional intervals describe uncertainty with the fitted models and partitions held fixed.

The transfer_checks.py command writes fresh S12–S15 summaries and the ordered attenuation distribution. The attenuation is calculated jointly before sorting. Diagnosis- and size-matched classification uses fixed thresholds and exact sampling without replacement. The included [training workflow](../training/README.md) describes model fitting and score generation using authorized original inputs and the historical GPU environment. New target slice selections and resampling of inner validation thresholds require additional score records.

## Matched-size AUC analysis (Supporting Information 1, Section S9)

In results/matched_size, summary.csv and architecture.csv provide Tables S9a and S9b. The latter table shows the allocation with minimum reuse. The file includes both strategies. The subset_draws.csv.gz file provides the external median, reduction and number of smaller absolute contrasts in each of 20,000 allocations per strategy. The count_distribution.csv table summarizes the number of smaller absolute contrasts, and fold_auc_replay.csv reports the matched pairs of source and full-cohort AUCs. File provenance.json records fold counts, seed and input digest.

From the root directory, run the following command to check these aggregate outputs, including the subset ranges, counts, and agreement with all 160 AUCs in S1.

    python Analysis/verify_matched_size.py

To reproduce the subset allocations from the authorized participant-level scores, write to a separate empty output directory.

    python Analysis/matched_size_auc.py /path/to/patient_predictions_all.csv --out Rebuilt/matched_size --reference Data/S1_all_160_original_recomputed_metrics.csv --repetitions 20000 --seed 20261216

The two transfer directions use the base seed and base seed plus one. Independent sampling across folds adds 100 to each seed. The allocation uses NumPy default_rng. The source contrasts stay fixed, and all architectures and both training arms use the same individuals in each fold. Signed contrasts are averaged across folds before taking absolute values. For each allocation, the reduction is the observed source median minus the median of the eight matched absolute external contrasts. All percentiles of this distribution describe the selected subsets conditional on the available data. The paired participant bootstrap is a distinct procedure.

All figures use Matplotlib and aggregate study results. The scripts require no MRI images.
