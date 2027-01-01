# Image preparation, training and external evaluation

These files produce the 80 source models and their 160 evaluations: two MRI converters, ten training notebooks (two cohorts, five folds) and two external evaluation notebooks. Each training notebook fits four architectures at 0% and 100% subject overlap.

## Environment

All 160 run records report Python 3.13.16, TensorFlow 2.21.0, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130, NumPy 2.4.6 and pandas 2.2.3. Training ran on an NVIDIA Tesla T4. [requirements.txt](requirements.txt) pins these versions, and [Data S6](../Data/S6_all_80_training_configuration_digest.csv) lists the settings of each run. Keras and TorchVision download the ImageNet weights on first use.

## Prepare the source cohorts

Obtain authorized NEUROCON and Tao Wu MRI files from the original provider; see [data access](../docs/DATA.md). Store the images, labels, manifests, cache, checkpoints and predictions in a private directory outside this repository. Set `COHORTMIRROR_WORKSPACE` to that directory in the notebook environment. In Colab, mount storage separately if needed.

Run the converters with the actual dataset paths, after installing the image-preparation dependencies (SimpleITK, NumPy, pandas and Pillow):

```sh
python training/preprocessing/convert_neurocon.py --raw-root /path/to/neurocon --output-root /private/workspace/Manifests/neurocon_processed
python training/preprocessing/convert_taowu.py --raw-root /path/to/taowu --output-root /private/workspace/Manifests/taowu_processed
```

The converters expect the diagnosis-specific source directories and create local PNG slices, selected-scan and slice manifests. If repeated acquisitions are present, select one T1 volume in the generated scan-selection file and rerun conversion. For the reference study, the NEUROCON control with duplicate acquisitions retained the volume without the duplicate suffix, as described in the article. The exact-black exclusion and model-input resizing are performed in the notebooks. Preserve the source ID representation and ordering privately to reproduce the seeded folds and donor selection.

The notebooks default to the generated manifest directories for images; set `COHORTMIRROR_NEUROCON_IMAGES` or `COHORTMIRROR_TAOWU_IMAGES` when PNGs are stored separately. `COHORTMIRROR_CACHE` can point to a separate private cache.

## Run source fits

| Source cohort | Notebooks | Source setting |
| --- | --- | --- |
| NEUROCON | [Five folds](neurocon/) | A |
| Tao Wu | [Five folds](tao_wu/) | B |

Open each fold notebook in the GPU environment. Configure the paths and first run the input and partition audits. Set `RUN_TRAINING = True` in the configuration cell to fit all four architectures at 0% and 100% overlap. Each notebook uses the fixed fold-specific seed and produces eight fits. Source evaluation uses the saved validation threshold and the identical test-image set for the two arms.

NEUROCON outputs are written under `NEUROCON_FiveFold_Results/fold_XX` and Tao Wu outputs under `TAU experiment two/fold_XX` in the private workspace.

## Evaluate the source models externally

| Source → Target | Notebook | External setting |
| --- | --- | --- |
| NEUROCON → Tao Wu | [External evaluation](external/neurocon_to_tao_wu.ipynb) | C |
| Tao Wu → NEUROCON | [External evaluation](external/tao_wu_to_neurocon.ipynb) | D |

Each external notebook inventories all 40 source checkpoints and thresholds before inference. Set `RUN_EXTERNAL_INFERENCE = True` to evaluate the complete independent target cohort. Model weights and source validation thresholds remain unchanged; no target fitting or calibration is performed.

## Check the results

The reference training configuration and partition summaries are provided as Data S6–S8. The complete archived source and external aggregate metrics are in Data S1. Run the [CPU verification](../README.md#quick-start) to reproduce the archived statistical findings without training models.

The notebooks keep the fitting and inference code of the study. For distribution, paths became configurable, saved outputs were cleared and explicit run switches were added. The archived results come from the original runs recorded in Data S6 and S7; models were not retrained for the release. The automated tests check notebook syntax, compare the settings of all ten training notebooks with the 80 archived run configurations and confirm that the external notebooks perform no fitting.
