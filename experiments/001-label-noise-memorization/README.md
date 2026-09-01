# 001 — Label Noise Memorization

A small-scale study of how neural networks transition from learning generalizable patterns to memorizing incorrect labels.

## Background

Deep neural networks have enough capacity to fit training datasets even when some training labels are incorrect.

An interesting part of this behavior is that memorization does not necessarily happen immediately.

During early training, a network may preferentially learn patterns that are shared across many samples and generalize to unseen data. As training continues, it may increasingly fit individual incorrectly labeled examples.

This can produce a training process resembling:

```text
Pattern Learning
      ↓
Improving Generalization
      ↓
Generalization Peak
      ↓
Noisy-label Memorization
```

Training accuracy may continue to improve even after validation performance has stopped improving or begun to decline.

This experiment attempts to observe and characterize that transition in a small, reproducible setting.

## Research Question

The primary question is:

> How does increasing synthetic label noise affect the transition from learning generalizable patterns to memorizing incorrect labels?

More specifically:

1. How quickly does the model learn cleanly labeled training samples?
2. When does the model begin fitting corrupted labels?
3. How does validation performance change as memorization increases?
4. How does label-noise ratio affect these dynamics?
5. Does the best-generalizing checkpoint occur before substantial noisy-label memorization?

## Scope

The primary experiment intentionally keeps most variables fixed.

The main independent variable is:

```text
synthetic label-noise ratio
```

Required conditions:

| Condition | Noise ratio |
| --- | ---: |
| Clean baseline | 0% |
| Low noise | 10% |
| Medium noise | 20% |
| High noise | 40% |

Each primary condition will be repeated with three training seeds.

The study is intended to observe a training phenomenon rather than compare algorithms for handling noisy labels.

## Dataset

The experiment uses Fashion-MNIST.

Fashion-MNIST contains grayscale 28×28 images from ten clothing categories.

The official training set contains 60,000 samples and the official test set contains 10,000 samples.

The planned split is:

```text
Official training set
60,000
├── Training
│   50,000
└── Validation
    10,000

Official test set
10,000
```

The split is deterministic.

Synthetic label noise is applied only to the training subset.

Validation and test sets remain clean.

## Synthetic Label Noise

The experiment uses symmetric synthetic label noise.

For a noise ratio \(r\):

1. select the corresponding fraction of training samples;
2. replace each selected label with another randomly selected class;
3. ensure the corrupted label differs from the original label;
4. keep the corruption fixed throughout training.

For each training sample, the experiment retains:

```text
original label
training label
is noisy
```

This allows model behavior on corrupted samples to be evaluated against both the true and corrupted labels.

## Model

The primary experiment uses one fixed small convolutional neural network:

```text
Input: 1 × 28 × 28
Conv2d(1, 32, 3 × 3, padding=1) → ReLU → MaxPool2d(2)
Conv2d(32, 64, 3 × 3, padding=1) → ReLU → MaxPool2d(2)
Flatten
Linear(64 × 7 × 7, 128) → ReLU
Linear(128, 10)
```

The model has 421,642 trainable parameters. This capacity is small enough for
practical local CPU and Intel XPU development runs while being large enough to
learn Fashion-MNIST and potentially memorize a meaningful fraction of corrupted
labels during extended training. Batch normalization and dropout are omitted to
keep the optimization dynamics and sources of randomness straightforward.

Model architecture is not an experimental variable in the primary study.

## Experimental Variables

### Independent variable

```text
label noise ratio
```

Values:

```text
0.0
0.1
0.2
0.4
```

### Repetition variable

Three training seeds are used for each formal condition.

### Controlled variables

The following are kept fixed across the primary comparison:

- dataset split;
- preprocessing;
- model architecture;
- model capacity;
- optimizer;
- learning rate;
- batch size;
- number of training epochs;
- evaluation procedure.

## Metrics

Metrics are recorded per epoch.

### Training loss

Measures optimization progress against the labels actually presented during training.

### Clean training accuracy

Accuracy calculated over training samples whose labels were not corrupted.

This shows how quickly the network learns ordinary samples.

### Corrupted-sample original-label accuracy

For corrupted samples, predictions are compared with their original clean labels.

This measures how strongly the network continues to follow the underlying class despite being trained on an incorrect target.

### Noisy-label memorization accuracy

For corrupted samples, predictions are compared with their corrupted training labels.

Increasing accuracy on this metric indicates that the model is learning to reproduce the deliberately incorrect labels.

The relationship between these two corrupted-sample metrics is a central part of the experiment.

### Validation loss and accuracy

The clean validation set is used to observe generalization throughout training.

### Test performance

The clean official test set is reserved for final evaluation after experimental decisions have been made.

## Expected Training Dynamics

A possible outcome is:

```text
Early training

clean accuracy       ↑ rapidly
validation accuracy  ↑
noisy memorization   low


Later training

clean accuracy       high
validation accuracy  peaks
noisy memorization   ↑


Late training

training fit         continues improving
noisy memorization   high
validation accuracy  stable or decreasing
```

This is an expected phenomenon, not a required result.

The analysis will be based on observed data rather than forcing results to fit this pattern.

## Experimental Procedure

### 1. Baseline

Train the fixed CNN using clean Fashion-MNIST training data.

Verify that:

- the data pipeline works;
- the model learns the task;
- metrics are correctly recorded;
- CPU execution works;
- Intel XPU execution works when available.

### 2. Noise generation

Implement deterministic symmetric label corruption.

Verify through tests that:

- the requested fraction of labels is corrupted;
- corrupted labels differ from original labels;
- original labels are preserved;
- the same data seed reproduces the same corruption.

### 3. Development runs

Use short runs and a single seed to determine a reasonable fixed training duration.

Development runs are not included in final results.

### 4. Freeze the primary configuration

Before formal runs:

- finalize the model;
- finalize optimizer and learning rate;
- finalize batch size;
- finalize training duration;
- run tests;
- run a training smoke test;
- commit the implementation.

All comparable formal runs should originate from the same code revision.

### 5. Formal runs

Run:

```text
4 noise conditions
×
3 training seeds
=
12 runs
```

Record per-epoch metrics and run metadata.

### 6. Aggregate results

Aggregate results across seeds.

Report both individual runs and summary statistics where useful.

### 7. Generate figures

Planned figures include at least:

1. clean training accuracy over epochs;
2. noisy-label memorization accuracy over epochs;
3. validation accuracy over epochs;
4. comparison of training dynamics across noise ratios.

Additional figures should only be added when they help answer the research question.

### 8. Final test evaluation

After the experimental configuration and analysis procedure are fixed, evaluate the selected final checkpoints on the official clean test set.

The test set must not influence training or model-selection decisions.

## Reproducibility

Each formal run should record metadata such as:

```text
run id
Git commit
timestamp
Python version
PyTorch version
device
noise ratio
data seed
training seed
epochs
batch size
optimizer
learning rate
model configuration
```

Formal result files should be small enough to commit to Git.

Generated figures should be reproducible from committed metric files without repeating model training.

## Hardware

Primary local hardware may use Intel XPU through PyTorch when available.

CPU execution remains the fallback.

The experiment must not require CUDA or an NVIDIA GPU.

Because Fashion-MNIST and the selected CNN are small, the primary study is intended to remain practical on local hardware.

## Technology Stack

- Python
- uv
- PyTorch
- torchvision
- NumPy
- Pandas
- Matplotlib
- pytest
- Ruff

The project deliberately avoids higher-level training and experiment-management frameworks.

## Optional Extension: Model Capacity

After the primary experiment is complete, an optional extension may investigate whether model capacity affects memorization behavior.

The extension should keep the same general CNN architecture and vary only capacity, for example:

```text
Small
Medium
Large
```

A representative fixed noise level such as 20% should be used.

Possible questions include:

- Does greater capacity cause noisy labels to be memorized earlier?
- Does capacity change the maximum degree of memorization?
- Does capacity change the gap between the generalization peak and later memorization?

This extension is optional and is not required for Experiment 001 to be considered complete.

## Non-goals

This experiment does not attempt to:

- introduce a novel training algorithm;
- solve learning with noisy labels;
- benchmark robust loss functions;
- compare multiple model architectures;
- benchmark multiple datasets;
- use realistic human annotation noise;
- perform large hyperparameter sweeps;
- maximize Fashion-MNIST accuracy;
- build a reusable training framework.

Follow-up questions should generally become separate experiments.

## Results

_To be completed after formal runs._

## Discussion

_To be completed after analysis._

## Limitations

_To be completed after analysis._

Expected limitations include the use of:

- one dataset;
- one primary model family;
- synthetic symmetric noise;
- relatively small-scale training.

## Conclusion

_To be completed after the experiment._
