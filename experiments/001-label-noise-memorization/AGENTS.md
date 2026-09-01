# AGENTS.md

## Experiment

`001-label-noise-memorization`

This experiment studies how a neural network transitions from learning generalizable patterns to memorizing incorrect labels under synthetic label noise.

Read `README.md` before making experiment-related changes.

The repository-level `AGENTS.md` defines rules shared by all experiments. This file defines additional constraints specific to Experiment 001.

## Primary Research Question

The primary question is:

> How does increasing synthetic label noise affect the transition from learning generalizable patterns to memorizing incorrect labels?

The experiment should focus on training dynamics rather than maximizing final classification accuracy.

## Dataset

Use Fashion-MNIST.

Split the official training set into:

- training set;
- validation set.

Use the official test set only for final evaluation.

A reasonable default split is:

```text
Official training set: 60,000
├── Training:          50,000
└── Validation:        10,000

Official test set:     10,000
```

The split must be deterministic and reproducible.

Synthetic label noise must only be applied to the training subset.

Validation and test labels must remain clean.

Do not add additional datasets to the primary experiment.

## Synthetic Label Noise

Use symmetric synthetic label noise.

Required primary noise ratios:

```text
0%
10%
20%
40%
```

For a sample selected for corruption, replace its original label with a randomly selected different class.

Noise must be generated once before training and remain unchanged throughout a run.

For every training sample, retain enough information to identify:

- original label;
- training label;
- whether the label was corrupted.

Do not regenerate corrupted labels between epochs.

Use explicit deterministic seeds for dataset-related randomness.

Where practical, keep dataset randomness separate from training randomness:

```text
data_seed
train_seed
```

`data_seed` controls operations such as:

- train/validation split;
- selection of noisy samples;
- corrupted-label assignment.

`train_seed` controls operations such as:

- model initialization;
- training data order;
- stochastic training behavior.

## Model

Use one fixed small convolutional neural network for the primary experiment.

The architecture and capacity must remain unchanged when comparing different noise ratios.

Do not add architecture comparisons to the primary experiment.

The following are out of scope:

- ResNet comparisons;
- MLP comparisons;
- Vision Transformers;
- pretrained models;
- ensembles;
- architecture searches.

The model only needs enough capacity to learn Fashion-MNIST and eventually memorize a meaningful fraction of noisy labels.

Do not increase model complexity merely to improve benchmark accuracy.

## Model Capacity Extension

Model capacity is an optional extension.

It must not block completion of the primary experiment.

Only consider it after the main label-noise experiment has been completed and its results are reproducible.

If performed:

- keep the same CNN family;
- vary capacity primarily through channel width;
- use a small number of capacity levels, such as Small / Medium / Large;
- keep the noise ratio fixed, preferably at 20%;
- do not turn the extension into an architecture benchmark.

## Controlled Variables

For the primary experiment, keep the following fixed unless a methodological issue requires a documented change:

- dataset split;
- preprocessing;
- model architecture;
- model capacity;
- optimizer;
- learning rate;
- batch size;
- training schedule;
- evaluation procedure.

The primary independent variable is:

```text
label noise ratio
```

Random seeds are repetitions used to estimate run-to-run variation, not additional research variables.

## Formal Runs

Development runs may use:

- fewer epochs;
- fewer samples;
- one training seed;
- CPU execution.

Development results must not be mixed with formal results.

The primary formal experiment should use:

```text
4 noise ratios
×
3 training seeds
=
12 formal runs
```

Before starting a formal comparison group:

1. finish the relevant implementation;
2. run tests;
3. run a small training smoke test;
4. commit the code;
5. record the Git commit;
6. run all comparable configurations from that committed revision.

If a result-affecting bug is discovered:

1. fix the bug;
2. commit the fix;
3. identify affected runs;
4. invalidate affected results;
5. rerun the affected comparison group.

Do not silently combine formal results generated from materially different code revisions.

## Metrics

The experiment is about training dynamics. Do not record only final accuracy.

At minimum, record per epoch:

- training loss;
- accuracy on clean training samples;
- accuracy against original labels on corrupted training samples;
- accuracy against corrupted training labels on corrupted training samples;
- validation loss;
- validation accuracy.

The two metrics on corrupted samples have different meanings:

### Original-label accuracy

For a corrupted sample, compare the model prediction with its original clean label.

This measures whether the model still follows the underlying class.

### Noisy-label memorization accuracy

For a corrupted sample, compare the model prediction with its corrupted training label.

This measures how strongly the model has memorized the incorrect label.

Together, these metrics should make the transition from learning the original pattern to memorizing the corrupted target observable.

Formal results should be stored in a machine-readable format.

Prefer CSV or similarly simple formats.

## Test Set Isolation

Do not use the official test set to:

- tune hyperparameters;
- select the model;
- choose model capacity;
- determine training duration;
- choose an epoch;
- choose a checkpoint;
- implement early stopping;
- decide whether a configuration is promising.

Use the validation subset for development and model-selection decisions.

Evaluate the test set only after the experimental configuration has been determined.

## Generalization and Memorization Analysis

The analysis should attempt to identify behavior corresponding to:

```text
Pattern Learning
      ↓
Generalization Peak
      ↓
Memorization
```

Do not force this interpretation if the collected results do not support it.

Unexpected or absent memorization behavior is a valid result.

Early stopping may be discussed as a secondary analysis by comparing the validation-selected checkpoint with later training states.

Do not turn the experiment into a benchmark of noise-robust training methods.

## Result Metadata

Each formal run should record enough metadata to reproduce and interpret the result.

Include where practical:

- run identifier;
- timestamp;
- Git commit;
- Python version;
- PyTorch version;
- device;
- noise ratio;
- data seed;
- training seed;
- number of epochs;
- batch size;
- optimizer;
- learning rate;
- model configuration.

Prefer a small manifest file over an experiment-tracking platform.

## Hardware

Prefer Intel XPU when available.

CPU must remain a supported fallback.

The experiment must not require NVIDIA CUDA.

CI and tests must not require XPU hardware.

Do not introduce distributed training.

## Dependencies

Keep dependencies small and direct.

Expected tools include:

- Python;
- uv;
- PyTorch;
- torchvision;
- NumPy;
- Pandas;
- Matplotlib;
- pytest;
- Ruff.

Do not introduce training or experiment-management frameworks unless a concrete requirement emerges.

In particular, do not add:

- PyTorch Lightning;
- Ignite;
- Hydra;
- MLflow;
- Weights & Biases;
- TensorBoard.

Do not build a reusable ML training framework.

## Testing

Tests should protect research correctness rather than maximize coverage.

Prioritize tests for:

- deterministic train/validation splitting;
- deterministic label-noise generation;
- corrupted labels always differing from original labels;
- preservation of original labels;
- correct clean/noisy sample identification;
- metric calculations;
- result serialization.

Where practical, include a small CPU smoke test covering:

```text
dataset
→ dataloader
→ model
→ loss
→ backward
→ optimizer
→ metrics
```

Full experiment training must not run as part of normal automated tests.

## Results and Artifacts

Do not commit:

- downloaded Fashion-MNIST data;
- virtual environments;
- caches;
- temporary logs;
- profiler output;
- intermediate checkpoints unless specifically required.

Commit small artifacts that support the research conclusion, including:

- final per-epoch metric data;
- aggregated result tables;
- run manifests;
- final figures.

Final figures should be reproducible from committed metric data without retraining the models.

## Non-goals

The following are outside the scope of the primary experiment:

- additional datasets;
- architecture comparisons;
- pretrained models;
- extensive hyperparameter searches;
- realistic or human-generated label noise;
- robust-loss comparisons;
- label-correction methods;
- Co-teaching;
- DivideMix;
- sample-selection algorithms;
- distributed training;
- reusable experiment frameworks;
- experiment-tracking platforms;
- production deployment.

Interesting follow-up questions should be recorded for future experiments instead of expanding Experiment 001.

## Definition of Done

The primary experiment is complete when:

1. Fashion-MNIST data preparation is reproducible.
2. The training subset can reproducibly generate 0%, 10%, 20%, and 40% symmetric label noise.
3. One fixed CNN is used for all primary comparisons.
4. Each primary noise condition has three formal training runs.
5. Clean-sample and noisy-sample training dynamics are recorded.
6. Validation dynamics are recorded.
7. Formal runs contain sufficient metadata for reproduction.
8. Final figures can be regenerated from committed result data.
9. The official test set has remained isolated from model-selection decisions.
10. The README documents methodology, results, limitations, and conclusion.
11. The primary research question has been answered as far as the collected evidence reasonably allows.

The optional model-capacity extension is not required for completion.