# Data access and rights

## MRI data

The NEUROCON and Tao Wu cohorts are distributed by the International Neuroimaging Data-sharing Initiative through its [Parkinson disease collection](https://fcon_1000.projects.nitrc.org/indi/retro/parkinsons.html). Obtain the images and diagnoses there and follow the data use terms of the provider.

## Included here

The CSV files hold aggregate results: metrics of each model, training configurations, partition counts, architecture comparisons, threshold summaries and resampling distributions. SHA-256 fingerprints of model weights and input manifests document provenance. Columns of the ordered bootstrap files are sorted separately, so rows are not paired draws.

## Held separately

MRI volumes, slice images, participant identifiers, participant-level scores and model weights are not distributed. Participant-level resampling needs the linked score table. The [training and evaluation code](../training/README.md) generates such scores from MRI obtained from the provider, and its manifests, weights and predictions belong in private storage.

## Rights

The MIT License covers the original software and its documentation. It does not extend to the MRI data, participant-level scores or the numerical results. Please cite the data providers and the article when using the results.
