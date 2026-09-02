# Pattern Learning and Noisy-label Memorization in a CNN under Symmetric Label Noise

English | [简体中文](REPORT.zh-CN.md)

## Abstract

This experiment studies how increasing synthetic label noise affects the transition from learning generalizable patterns to memorizing incorrect labels. It uses Fashion-MNIST, deterministically divides the official 60,000-sample training set into 50,000 training and 10,000 validation samples, and isolates the official 10,000-sample test set until final evaluation. The primary experiment uses one fixed two-convolution network under 0%, 10%, 20%, and 40% symmetric training-label noise. Each condition is repeated with three training seeds, producing 12 formal runs of 30 epochs each.

The experiment records clean-sample training accuracy, original-label accuracy on corrupted samples, noisy-label accuracy on corrupted samples, and clean validation performance. The results show that the model first learns patterns that generalize and only later increasingly fits the corrupted targets. As noise rises from 0% to 40%, the mean validation-selected epoch moves from 15.0 to 6.0. Official-test accuracy at the selected checkpoint declines only from 91.81% to 89.38%, whereas epoch-30 validation accuracy declines from 91.87% to 62.96%. In every noisy condition, noisy-label accuracy eventually substantially exceeds original-label accuracy while validation performance deteriorates.

These results support a pattern-learning → generalization-peak → noisy-label-memorization process. Within the scope of this experiment, higher label noise shortens the useful generalization window and amplifies late-training generalization damage. It does not, however, make every corrupted sample become memorized earlier or more completely within the fixed training schedule.

## 1. Background and motivation

A sufficiently capable neural network can learn shared structure in a dataset, but it can also fit incorrect targets attached to individual training examples. Final training accuracy alone cannot distinguish the two behaviors: better agreement with the training labels may reflect either learning the underlying classes or memorizing deliberately corrupted labels.

The trajectory of training is therefore more informative than a single endpoint. A possible process is:

```text
Pattern Learning
      ↓
Improving Generalization
      ↓
Generalization Peak
      ↓
Noisy-label Memorization
```

If this process occurs, training loss and training-label accuracy may continue to improve after clean validation performance has stopped improving or begun to decline. By retaining both the original and actual training labels, this experiment separately measures whether predictions on corrupted samples follow the underlying class or the artificial target.

The goal is not to propose a new robust-training method or compare architectures and losses. It is to answer a training-dynamics question in a small, controlled, locally reproducible setting.

## 2. Research questions and hypotheses

### 2.1 Primary question

> How does increasing synthetic label noise affect the transition from learning generalizable patterns to memorizing incorrect labels?

### 2.2 Subquestions

1. How quickly does the model learn cleanly labeled training samples?
2. When does the model begin fitting corrupted training labels?
3. How does clean validation performance change as memorization increases?
4. How does noise ratio affect the generalization peak and late-training performance?
5. Does the validation-selected checkpoint occur before substantial noisy-label memorization?

### 2.3 Pre-experiment expectations

The experiment was designed around the expectations that:

- shared visual patterns would dominate early training;
- clean validation accuracy would peak before extensive noisy-label memorization;
- continued training would increase noisy-label accuracy and reduce original-label accuracy on corrupted samples; and
- more label noise would cause greater generalization damage and might move the relevant transition earlier.

The last expectation must be split into two claims: an earlier validation peak is not the same as earlier memorization of each corrupted sample.

## 3. Method

### 3.1 Variables and controls

The primary independent variable is the training-label noise ratio:

```text
0%, 10%, 20%, 40%
```

Training seeds are repetitions used to describe run-to-run variation, not another experimental variable. The following remain fixed across noise conditions:

- dataset and train/validation split;
- image preprocessing;
- model architecture and capacity;
- optimizer and learning rate;
- batch size;
- training duration;
- metric definitions; and
- validation and test procedures.

### 3.2 Dataset and deterministic split

The experiment uses Fashion-MNIST, consisting of single-channel 28 × 28 grayscale images from ten clothing categories.

The official training set is divided into:

```text
Official training set: 60,000
├── Training subset:  50,000
└── Validation subset: 10,000
```

The split is determined by `data_seed = 2025`. Training and validation indices are disjoint and exhaust the official training set. Images are converted with `ToTensor` and normalized with mean 0.5 and standard deviation 0.5. The preprocessing uses no validation- or test-set statistics.

The official 10,000-sample test set is not used for training, hyperparameter decisions, epoch choice, or checkpoint selection.

### 3.3 Symmetric label noise

Label noise is applied only to the 50,000 training samples. For ratio \(r\), the pipeline deterministically selects \(r \times 50{,}000\) samples and replaces each selected label with a randomly selected different class. A replacement label is never allowed to equal the original label.

Every training sample retains:

```text
original_label   Original clean label
training_label   Label used to calculate loss
is_corrupted     Whether the label was replaced
```

Corruption is generated once before training and remains fixed across all epochs. Validation and test labels remain clean.

The 40% condition still contains 60% correct training labels. For any sample, the probability that a particular wrong class becomes its training label is \(0.4 / 9 \approx 4.44\%\), so this condition is not equivalent to fully random labels.

### 3.4 Separation of randomness

The experiment uses two explicit classes of seeds:

- `data_seed` controls the train/validation split, corrupted-sample selection, and replacement-label assignment;
- `train_seed` controls model initialization, training order, and stochastic training behavior.

Formal runs fix `data_seed = 2025` and use `train_seed ∈ {0, 1, 2}` for every noise condition. The three repetitions therefore share the same split and corruption for a condition while varying training randomness.

### 3.5 Fixed model

Every condition uses the same `SmallCNN`:

```text
Input: 1 × 28 × 28
Conv2d(1, 32, 3 × 3, padding=1) → ReLU → MaxPool2d(2)
Conv2d(32, 64, 3 × 3, padding=1) → ReLU → MaxPool2d(2)
Flatten
Linear(64 × 7 × 7, 128) → ReLU
Linear(128, 10)
```

The model has 421,642 trainable parameters. It can learn Fashion-MNIST and fit a meaningful fraction of corrupted labels after extended training while remaining practical for local CPU and Intel XPU use. Batch normalization and dropout are omitted to reduce additional state and randomness.

Architecture and capacity are not experimental variables. ResNets, MLPs, Vision Transformers, pretrained models, and other architectures are outside the primary scope.

### 3.6 Training configuration

| Item | Setting |
| --- | --- |
| Loss | Cross-entropy |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 30 |
| Training seeds | 0, 1, 2 |
| Noise ratios | 0%, 10%, 20%, 40% |
| Formal-run device | Intel XPU |

After every epoch, the complete training subset is evaluated in a fixed order, followed by loss and accuracy on the clean validation subset. The epoch with the highest validation accuracy is recorded as the run's best checkpoint. Training still continues through epoch 30 so that late memorization dynamics remain observable.

### 3.7 Metric definitions

Six metrics are recorded per epoch.

#### Training loss

Cross-entropy is calculated against the actual training labels. For corrupted samples, these are the artificial replacement labels.

#### Clean-sample training accuracy

Accuracy over samples where `is_corrupted = false`. It measures how quickly and completely the model fits ordinary training examples.

#### Original-label accuracy on corrupted samples

For samples where `is_corrupted = true`, predictions are compared with `original_label`. This measures whether the model still follows the image's underlying class.

#### Noisy-label accuracy on corrupted samples

For samples where `is_corrupted = true`, predictions are compared with `training_label`. This measures whether the model reproduces the deliberately incorrect target.

#### Validation loss and accuracy

Both are calculated on the 10,000 clean validation samples. They describe generalization during training and select the best checkpoint for each run.

The 0% condition contains no corrupted samples. Its two corrupted-sample metrics are therefore `NaN`, meaning not applicable rather than missing data or a calculation failure.

### 3.8 Formal procedure and test isolation

The complete procedure was:

1. finish implementation, unit tests, and CPU/XPU smoke tests;
2. use development runs to choose a fixed 30-epoch duration;
3. freeze the model, optimizer, configuration, and metrics;
4. run the 4 × 3 formal matrix from a clean, committed Git revision;
5. retain per-epoch CSV files, manifests, and validation-selected checkpoints;
6. after formal training was completed and committed, use a separate evaluator to read the official test set once for each selected checkpoint; and
7. generate aggregate tables and figures from machine-readable metrics.

Formal training comes from Git commit `53306c9967c701911cbed0287d61f17283e0bd2f`. Final evaluation code comes from commit `b3735b1c1529f323c476a8b606721f6c72accbbb`. Both manifests record a clean worktree.

## 4. Results

### 4.1 Formal-batch integrity

Formal batch `20260901T125812951478Z_53306c9967c7` completed all 12 planned runs: three seeds for each of four noise conditions and 30 epochs per run. The analysis program verifies that:

- the condition matrix has no missing or duplicate runs;
- every run contains 30 consecutive epochs;
- each manifest's best epoch matches the per-epoch validation metrics;
- the 12 final-test rows map one-to-one to the 12 validation-selected checkpoints; and
- validation and official-test labels are clean.

All means below are calculated across three training seeds. Uncertainty is one sample standard deviation (`ddof=1`), not a confidence interval.

### 4.2 Overall training dynamics

![Training dynamics under different label-noise ratios](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/training_dynamics.png)

Clean-sample training accuracy rises quickly under every condition, showing that label noise does not prevent the model from learning prominent shared visual patterns. Even at 40% noise, epoch-30 clean-sample accuracy reaches 96.94%.

Under noise, original-label accuracy on corrupted samples initially rises or remains high as general patterns are learned, while noisy-label accuracy begins near zero. Continued training separates the two: original-label accuracy falls and noisy-label accuracy rises. Validation accuracy crosses its peak and then declines at the same time.

This combination is more informative than training loss alone. Late training is not a failure to learn; it increasingly learns targets that conflict with clean generalization.

### 4.3 Generalization peak and memorization timing

![Pattern learning, generalization peak, and noisy-label memorization](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/memorization_transition.png)

| Noise ratio | Best validation epoch | First epoch with noisy-label accuracy ≥10% | First epoch with noisy-label accuracy above original-label accuracy |
| ---: | ---: | ---: | ---: |
| 0% | 15.0 ± 5.6 | Not applicable | Not applicable |
| 10% | 8.3 ± 0.6 | 12.0 ± 0.0 | 18.3 ± 0.6 |
| 20% | 7.3 ± 0.6 | 12.7 ± 0.6 | 19.3 ± 1.2 |
| 40% | 6.0 ± 0.0 | 12.0 ± 0.0 | 19.3 ± 0.6 |

The generalization peak clearly moves earlier as noise increases: from mean epoch 15 without noise to epoch 6 at 40% noise. The two direct memorization-timing metrics do not move monotonically earlier. Noisy-label accuracy reaches 10% around epochs 12–13 under every noisy condition, and overtakes original-label accuracy around epochs 18–20.

The evidence therefore supports “more noise causes generalization to deteriorate earlier,” but not the simpler statement “more noise makes every incorrect label become memorized earlier.” Greater noise increases the overall conflict between training targets and true patterns enough to shorten the useful generalization window even though the per-corrupted-sample crossover does not advance with it.

### 4.4 State at the end of training

| Noise ratio | Epoch-30 training loss | Clean training accuracy | Corrupted original-label accuracy | Corrupted noisy-label accuracy | Epoch-30 validation accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0.014 ± 0.005 | 99.51% ± 0.20% | Not applicable | Not applicable | 91.87% ± 0.17% |
| 10% | 0.061 ± 0.011 | 99.35% ± 0.10% | 11.12% ± 3.59% | 87.47% ± 4.15% | 85.22% ± 0.55% |
| 20% | 0.158 ± 0.023 | 98.62% ± 0.38% | 15.48% ± 3.49% | 81.14% ± 3.46% | 78.04% ± 1.02% |
| 40% | 0.383 ± 0.029 | 96.94% ± 0.25% | 18.39% ± 1.98% | 73.80% ± 2.19% | 62.96% ± 0.85% |

Every noisy condition strongly favors the incorrect training targets by epoch 30. At the same time, higher-noise conditions retain higher training loss and lower noisy-label accuracy, indicating that the fixed model and schedule have not completely fitted all artificial targets.

This does not make higher noise less harmful. The 40% condition contains 20,000 corrupted training samples. Although the model predicts the incorrect target for only about 73.80% of them, clean validation accuracy has already fallen to 62.96%. Both the number of incorrect targets and their aggregate optimization conflict increase with noise, so per-corrupted-sample noisy-label accuracy alone does not measure total harm.

### 4.5 Validation and official-test performance

![Generalization performance and best-checkpoint timing](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/generalization_summary.png)

| Noise ratio | Best validation accuracy | Official-test accuracy | Epoch-30 validation accuracy | Best epoch |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 92.55% ± 0.17% | 91.81% ± 0.14% | 91.87% ± 0.17% | 15.0 ± 5.6 |
| 10% | 91.56% ± 0.22% | 91.02% ± 0.39% | 85.22% ± 0.55% | 8.3 ± 0.6 |
| 20% | 91.18% ± 0.14% | 90.71% ± 0.06% | 78.04% ± 1.02% | 7.3 ± 0.6 |
| 40% | 90.05% ± 0.47% | 89.38% ± 0.14% | 62.96% ± 0.85% | 6.0 ± 0.0 |

From 0% to 40% noise:

- best validation accuracy declines by about 2.50 percentage points;
- official-test accuracy at the validation-selected checkpoint declines by about 2.43 percentage points;
- epoch-30 validation accuracy declines by about 28.91 percentage points; and
- the mean best epoch moves 9 epochs earlier.

At 40% noise, best and epoch-30 validation accuracy differ by about 27.09 percentage points. The corresponding clean-condition gap is only about 0.68 percentage points. The main effect of noise is therefore not merely a lower attainable peak, but a much larger difference between the best checkpoint and the late-training state.

Official-test accuracy follows the same directional pattern as best validation accuracy, with gaps of approximately 0.48–0.74 percentage points. Test results do not change the model-selection conclusion; they confirm that validation-selected checkpoints retain similar performance on clean data that did not participate in selection.

## 5. Discussion

### 5.1 Answer to the primary question

Increasing label noise has two distinguishable effects in this experiment.

First, the model can still extract shared visual structure early. Clean-sample training accuracy rises quickly under all four conditions, and selected-checkpoint test accuracy under noise remains around 89%–91%. The large number of correct labels and patterns shared across samples dominate early training.

Second, continued training progressively improves the fit to incorrect targets. Noisy-label accuracy rises, original-label accuracy on corrupted samples falls, and validation performance declines. More noise moves the validation peak earlier and makes the post-peak decline more severe.

The experiment therefore supports a staged training process rather than a simple picture in which correct and incorrect targets are learned equally from the beginning.

### 5.2 Why noisy-label accuracy is lower at 40% noise

Epoch-30 noisy-label accuracy is 73.80% under 40% noise, below the 87.47% observed under 10% noise. This should not be interpreted as greater noise robustness.

The number of corrupted samples rises from 5,000 to 10,000 and then 20,000. A fixed-capacity model must fit more artificial targets that share little structure, and a fixed 30-epoch schedule provides limited optimization opportunity per target. The model therefore memorizes each target less completely than in lower-noise conditions, while the broader incorrect supervision already causes much greater damage to clean generalization.

The result requires noisy-label and validation accuracy to be interpreted together. Lower noisy-label accuracy by itself does not imply weaker harm.

### 5.3 Implications for checkpoint selection and early stopping

Early stopping is not compared as an algorithm, but validation-selected checkpoints provide a direct secondary analysis. Under noise, the best checkpoints occur well before epoch 30 and retain high official-test accuracy. Ordinary cross-entropy training therefore has a limited generalization window under corrupted labels.

A falling training loss is not evidence that generalization is still improving. Later loss reductions may come precisely from further fitting incorrect supervision. The clean validation set is therefore essential for identifying the generalization peak.

### 5.4 Run-to-run variation

The selected epoch is relatively stable across the three seeds for 10%, 20%, and 40% noise. The clean condition selects epochs 10, 21, and 14 and therefore has greater timing variation. Validation accuracy changes little during late clean training, so small fluctuations can alter the discrete best epoch without materially changing performance.

The sample standard deviation of test accuracy is 0.39% under 10% noise and 0.06% under 20% noise. With only three runs per condition, these differences are descriptive and cannot support strong conclusions about variance or fine-grained ordering between conditions.

## 6. Validity boundaries and limitations

### 6.1 Internal validity

The experiment fixes the split, preprocessing, model, optimizer, learning rate, batch size, duration, and evaluation procedure, limiting the primary change to label-noise ratio. Dataset and training randomness are separated, and all formal runs come from one clean Git revision, reducing the risk that implementation differences are mixed into the comparison.

One `data_seed` remains a limitation: the experiment does not measure variation from a different train/validation split or a different set of corrupted examples. All four conditions also use the same corruption family rather than comparing different noise processes.

### 6.2 Construct validity

Noisy-label accuracy directly measures whether the model output equals the artificial training label, but it captures behavioral fitting rather than establishing a particular internal memory mechanism. The combination of falling original-label accuracy and rising noisy-label accuracy supports a behavioral interpretation of memorization; it does not reveal the exact representation learned inside the network.

Symmetric noise provides controlled incorrect supervision. Real annotation errors are often related to class, image difficulty, or annotator behavior, so the experiment measures a phenomenon under synthetic symmetric noise rather than realistic labeling mistakes.

### 6.3 Statistical validity

Each condition contains only three training seeds. The report uses arithmetic means and sample standard deviations to describe variation. It does not calculate confidence intervals or perform hypothesis tests or multiple-comparison procedures. In particular, sub-percentage-point differences between the 10% and 20% conditions should not be treated as stable, universal, or statistically significant ordering.

Best epoch is a discrete selection and can be sensitive to small validation fluctuations. The larger clean-condition standard deviation illustrates this limitation.

### 6.4 External validity

The experiment contains only:

- one dataset, Fashion-MNIST;
- one fixed two-convolution network;
- one optimizer and learning rate;
- one symmetric label-noise process; and
- one 30-epoch schedule.

The findings therefore cannot be directly generalized to more complex natural images, different capacities, pretrained models, human annotation errors, or other optimization strategies. Capacity, other datasets, and more realistic noise should be separate follow-up experiments rather than retroactive extensions of this conclusion.

### 6.5 Reproduction boundaries

The data split and label corruption are deterministic under the same `data_seed`. Dependencies, configuration, Git revisions, device, and run metadata are recorded. Final figures can be regenerated from committed CSV files without retraining.

Low-level CPU and XPU kernels may produce small numerical differences. The reproduction target is the same data and corruption, similar numerical results, and the same overall dynamics, not bitwise-identical results across hardware.

Model checkpoints are not committed because of their size and repository policy. A fresh clone can reproduce aggregate tables and figures, but official-test evaluation must begin by retraining a new formal batch to produce local checkpoints.

## 7. Conclusion

This experiment observes a clear pattern-learning → generalization-peak → noisy-label-memorization process for a fixed small CNN on Fashion-MNIST. The model first learns shared structure that generalizes; with continued training, it increasingly fits the artificial labels, original-label accuracy on corrupted samples falls, noisy-label accuracy rises, and clean validation performance deteriorates.

Increasing noise moves the validation peak earlier and greatly enlarges the difference between the best checkpoint and the late-training state. From 0% to 40% noise, official-test accuracy at the selected checkpoint declines by only about 2.43 percentage points, while epoch-30 validation accuracy declines by about 28.91 percentage points. Noise therefore changes the training dynamics and useful model-selection window much more than selected-checkpoint accuracy alone suggests.

The evidence does not show that more noise makes every incorrect target become memorized noticeably earlier or more completely. A more accurate account is that additional noise introduces more conflicting supervision and ends the generalization window sooner. The fixed model then fits part of those incorrect targets over time, causing greater aggregate generalization damage.

The primary research question is answered within the declared scope. Capacity, other datasets, realistic annotation errors, and robust-training methods are candidates for new experiments rather than unfinished parts of Experiment 001.

## 8. Reproduction and research artifacts

See the [English README](README.md) for complete environment setup, formal-training, and one-time test commands.

Regenerate summaries and figures from committed metrics with:

```powershell
uv sync --frozen
uv run python main.py analyze --batch results/formal/20260901T125812951478Z_53306c9967c7
```

Primary evidence files:

- [`batch_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/batch_manifest.json): formal matrix, configuration, completion state, and training Git revision;
- [`test_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/test_manifest.json): test isolation, environment, and training/evaluation revisions;
- [`epoch_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/epoch_summary.csv): dynamics aggregated by noise ratio and epoch;
- [`run_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/run_summary.csv): summary of all 12 formal runs;
- [`condition_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/condition_summary.csv): means and sample standard deviations for the four conditions;
- [`test_metrics.csv`](results/formal/20260901T125812951478Z_53306c9967c7/test_metrics.csv): official-test results for the 12 validation-selected checkpoints; and
- [`analysis_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/analysis_manifest.json): analysis policy, input scope, source revisions, and figure inventory.

## Appendix A: Formal configuration summary

```toml
[data]
root = ".data"
data_seed = 2025
noise_ratios = [0.0, 0.1, 0.2, 0.4]
download = false

[model]
name = "small_cnn"

[loader]
batch_size = 128
num_workers = 0
pin_memory = false

[training]
train_seeds = [0, 1, 2]
epochs = 30

[optimization]
name = "adam"
learning_rate = 0.001

[runtime]
device = "auto"
```

## Appendix B: Formal environment

```text
Python       3.14.7
PyTorch      2.13.0+xpu
torchvision  0.28.0+xpu
Device       Intel(R) Arc(TM) 140T GPU (32GB)
Formal runs  12
Epochs/run   30
```
