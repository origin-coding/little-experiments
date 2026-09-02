# 001 — Label Noise Memorization

English | [简体中文](README.zh-CN.md)

Full report: [English](REPORT.md) | [简体中文](REPORT.zh-CN.md)

This small, reproducible research experiment observes how a convolutional neural network transitions from learning generalizable patterns to memorizing deliberately incorrect labels.

The experiment uses Fashion-MNIST and one fixed small CNN. The only primary variable is the amount of symmetric noise in the training labels. The goal is not to maximize benchmark accuracy or compare noise-robust methods, but to record the following training process:

```text
Pattern Learning
      ↓
Generalization Peak
      ↓
Noisy-label Memorization
```

## Main findings

- Under label noise, the model first learns visual patterns that generalize to the clean validation and test sets. It increasingly fits the artificial labels only later in training.
- Higher noise moves the validation peak earlier. The mean best epochs for 0%, 10%, 20%, and 40% noise are 15.0, 8.3, 7.3, and 6.0, respectively.
- As training continues, noisy-label accuracy rises while original-label accuracy on corrupted samples and clean validation accuracy fall. The training objective continues to improve, but it becomes progressively less aligned with generalization.
- Validation-selected checkpoints degrade moderately with noise, whereas final-epoch validation performance degrades sharply. At 40% noise, the selected checkpoint still reaches 89.38% official-test accuracy, while final-epoch validation accuracy falls to 62.96%.
- More noise does not mean that every corrupted sample is memorized more completely within the fixed 30-epoch schedule. The 40% condition contains more incorrect targets and ends with lower per-corrupted-sample noisy-label accuracy than the lower-noise conditions, yet suffers greater overall generalization damage.

These findings describe Fashion-MNIST, the fixed CNN, symmetric label noise, and the 30-epoch schedule used here. They should not be treated as universal claims about every dataset or neural network.

## Key figures

Lines or points show the mean across three training seeds. Bands or error bars show one sample standard deviation.

### Overall training dynamics

![Training dynamics under different label-noise ratios](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/training_dynamics.png)

All conditions learn clean samples quickly. On corrupted samples, early predictions still favor the original class. Later, noisy-label accuracy rises while original-label and validation accuracy fall.

### Memorization transition

![Pattern learning, generalization peak, and noisy-label memorization](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/memorization_transition.png)

The noisy conditions exhibit a continuous pattern-learning → generalization-peak → memorization process. Noisy-label accuracy overtakes original-label accuracy around epochs 18–20 on average, well after the validation-selected checkpoints.

### Generalization and checkpoint timing

![Generalization performance and best-checkpoint timing](results/formal/20260901T125812951478Z_53306c9967c7/analysis/figures/generalization_summary.png)

Best validation and selected-checkpoint test accuracy decline gradually with noise, while final-epoch validation accuracy declines much more sharply. Higher noise also moves the selected checkpoint earlier.

## Research question

The primary research question is:

> How does increasing synthetic label noise affect the transition from learning generalizable patterns to memorizing incorrect labels?

The experiment asks:

1. How quickly does the model learn cleanly labeled training samples?
2. When does the model begin fitting corrupted training labels?
3. How does clean validation performance change as memorization increases?
4. How does the noise ratio affect the timing of the generalization peak and late-training performance?
5. Does the best-generalizing checkpoint occur before substantial noisy-label memorization?

## Experimental design

| Item | Setting |
| --- | --- |
| Dataset | Fashion-MNIST |
| Official training-set split | 50,000 training / 10,000 validation |
| Official test set | 10,000 clean samples, reserved for final evaluation |
| Label noise | 0%, 10%, 20%, and 40% symmetric noise |
| Model | Fixed two-convolution `SmallCNN`, 421,642 trainable parameters |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Formal schedule | 30 epochs |
| Data seed | `data_seed = 2025` |
| Training seeds | `train_seed ∈ {0, 1, 2}` |
| Formal runs | 4 noise conditions × 3 training seeds = 12 runs |
| Checkpoint selection | Epoch with the highest validation accuracy in each run |
| Formal-run device | Intel XPU |
| Supported devices | Intel XPU with CPU fallback |

Except for label-noise ratio and the repeated training seeds, the split, preprocessing, architecture, optimizer, learning rate, batch size, schedule, and evaluation procedure remain fixed.

### Dataset split and test isolation

The official 60,000-sample Fashion-MNIST training set is deterministically divided using `data_seed`:

```text
Official Fashion-MNIST training set: 60,000
├── Training:                       50,000
└── Validation:                     10,000

Official Fashion-MNIST test set:    10,000
```

Label noise is applied only to the 50,000-sample training subset. Validation and test labels always remain clean.

Formal training and checkpoint selection use only the training and validation subsets. The official test set is opened by a separate, one-time `final-test` command only after the configuration, formal batch, and checkpoint-selection rule have been frozen. Test results were not used to alter the model, learning rate, training duration, or selected epoch.

### Symmetric label noise

For noise ratio \(r\), the pipeline:

1. deterministically selects the corresponding fraction of training samples;
2. assigns each selected sample a training label different from its original class;
3. keeps the corruption fixed throughout training; and
4. preserves the original label, training label, and corruption flag.

Every training sample therefore carries:

```text
original_label   Original clean label
training_label   Label used by the loss function
is_corrupted     Whether the label was replaced
```

Forty-percent symmetric noise is not close to a fully random dataset: 60% of the training labels remain correct, and the probability of assigning any particular wrong class is \(0.4 / 9 \approx 4.44\%\).

### Random seeds

Dataset and training randomness are explicitly separated:

- `data_seed` controls the train/validation split, corrupted-sample selection, and replacement-label assignment;
- `train_seed` controls model initialization, training order, and stochastic training behavior.

Changing `train_seed` therefore estimates run-to-run variation without changing the split or corrupted labels.

### Fixed model

The primary experiment uses one architecture:

```text
Input: 1 × 28 × 28
Conv2d(1, 32, 3 × 3, padding=1) → ReLU → MaxPool2d(2)
Conv2d(32, 64, 3 × 3, padding=1) → ReLU → MaxPool2d(2)
Flatten
Linear(64 × 7 × 7, 128) → ReLU
Linear(128, 10)
```

The model has 421,642 trainable parameters. It is large enough to learn Fashion-MNIST and memorize a meaningful fraction of corrupted labels, while remaining practical for local CPU and Intel XPU runs. Batch normalization and dropout are omitted to keep the optimization dynamics and sources of randomness straightforward.

Architecture comparison is outside the primary experiment. ResNets, MLPs, Vision Transformers, pretrained models, and architecture search are intentionally excluded.

### Metrics

Every epoch records:

- training loss;
- clean-sample training accuracy;
- original-label accuracy on corrupted samples;
- noisy-label accuracy on corrupted samples;
- clean validation loss; and
- clean validation accuracy.

The two corrupted-sample metrics have different meanings:

- **Original-label accuracy** measures whether the model still follows the image's underlying class.
- **Noisy-label accuracy** measures whether the model reproduces the deliberately incorrect training target.

The 0% condition contains no corrupted samples, so both corrupted-sample metrics are recorded as `NaN`, meaning “not applicable,” rather than a failed calculation.

## Formal results

The results below come from formal batch [`20260901T125812951478Z_53306c9967c7`](results/formal/20260901T125812951478Z_53306c9967c7). Each condition contains three training seeds. Uncertainty is one sample standard deviation (`ddof=1`), not a confidence interval.

| Training-label noise | Best validation accuracy | Official-test accuracy | Epoch-30 validation accuracy | Best epoch |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 92.55% ± 0.17% | 91.81% ± 0.14% | 91.87% ± 0.17% | 15.0 ± 5.6 |
| 10% | 91.56% ± 0.22% | 91.02% ± 0.39% | 85.22% ± 0.55% | 8.3 ± 0.6 |
| 20% | 91.18% ± 0.14% | 90.71% ± 0.06% | 78.04% ± 1.02% | 7.3 ± 0.6 |
| 40% | 90.05% ± 0.47% | 89.38% ± 0.14% | 62.96% ± 0.85% | 6.0 ± 0.0 |

At epoch 30, mean noisy-label accuracy on corrupted samples is 87.47%, 81.14%, and 73.80% for the 10%, 20%, and 40% conditions. The corresponding original-label accuracies have fallen to 11.12%, 15.48%, and 18.39%. The model has therefore shifted strongly toward fitting the incorrect training targets.

The selected checkpoints show the same directional trend on validation and official-test data. Test evaluation did not change checkpoint selection; it only measured final generalization after the experiment was frozen.

## Requirements

- Python 3.14;
- [uv](https://docs.astral.sh/uv/);
- XPU-enabled PyTorch and torchvision;
- Intel XPU preferred, with CPU fallback; and
- no NVIDIA CUDA requirement.

The recorded formal environment is:

```text
Python       3.14.7
PyTorch      2.13.0+xpu
torchvision  0.28.0+xpu
Device       Intel(R) Arc(TM) 140T GPU (32GB)
```

`pyproject.toml` declares dependencies, `uv.lock` locks them, and `.python-version` selects Python 3.14.

## Command reference

Run commands from the experiment directory:

```powershell
cd experiments/001-label-noise-memorization
```

### 1. Sync locked dependencies

```powershell
uv sync --frozen
```

`--frozen` prevents uv from changing the lock file during reproduction. After intentionally changing dependencies in `pyproject.toml`, regenerate and synchronize the lock:

```powershell
uv lock
uv sync
```

### 2. Inspect the CLI

```powershell
uv run python main.py --help
uv run python main.py train --help
uv run python main.py formal --help
uv run python main.py final-test --help
uv run python main.py analyze --help
```

Commands that perform computation accept:

```text
--device auto   Use XPU when available, otherwise CPU; this is the default
--device xpu    Require Intel XPU and fail if it is unavailable
--device cpu    Require CPU
```

### 3. Download the untouched dataset

```powershell
uv run python main.py prepare-data --config configs/development.toml
```

This downloads the unmodified official Fashion-MNIST training and test files to `.data/`. It does not split data, generate noise, or train a model. `.data/` is ignored by Git. Training configurations default to `download = false`, so run this command first.

### 4. Run real-data smoke tests

```powershell
uv run python main.py smoke --config configs/development.toml --device auto
uv run python main.py smoke --config configs/development.toml --device cpu
uv run python main.py smoke --config configs/development.toml --device xpu
```

Each command performs one real-batch forward pass, loss calculation, backward pass, and optimizer step. `smoke` saves no results and does not read the official test set. The explicit XPU command requires available Intel XPU hardware.

### 5. Run a development experiment

```powershell
uv run python main.py train --config configs/development.toml --device auto
```

The default development configuration uses 5 epochs, one training seed, and 0% noise. It writes to `results/debug/`. Development configuration may be changed for short exploratory runs, but development results must not be mixed with formal results.

One run produces:

```text
results/debug/<run-id>/
├── metrics.csv      Per-epoch training and validation metrics
├── manifest.json    Configuration, environment, Git state, and best epoch
├── best.pt          Highest-validation-accuracy checkpoint
└── final.pt         Final-epoch checkpoint
```

`results/debug/` and `*.pt` are ignored by Git.

### 6. Run the formal 4 × 3 batch

Before starting, ensure that the dataset is available; tests, static checks, and a real-data smoke test pass; the implementation and configuration are committed; and the Git worktree is completely clean.

```powershell
uv run python main.py formal --config configs/formal.toml --device auto
```

To require Intel XPU:

```powershell
uv run python main.py formal --config configs/formal.toml --device xpu
```

`formal` refuses to start from a dirty worktree. It sequentially runs 0%, 10%, 20%, and 40% noise with training seeds 0, 1, and 2, and associates all 12 runs with one Git commit.

```text
results/formal/<batch-id>/
├── batch_manifest.json
├── <run-id>/
│   ├── metrics.csv
│   ├── manifest.json
│   ├── best.pt
│   └── final.pt
└── ... 12 run directories in total
```

Per-run CSV and JSON files are small research artifacts that should be retained. Checkpoints are required for the later one-time test step, but are ignored by Git and should not be committed.

### 7. Evaluate the official test set once

Only perform this step after freezing the formal configuration, runs, checkpoint-selection rule, and evaluator.

```powershell
uv run python main.py final-test --batch results/formal/<batch-id> --device auto
```

For example, for a newly created batch:

```powershell
uv run python main.py final-test --batch results/formal/20260902T010203000000Z_abcdef123456 --device xpu
```

The command requires a completed 12-run batch, every validation-selected `best.pt`, committed formal CSV/manifests and evaluator code, a clean worktree, and no existing `test_metrics.csv` or `test_manifest.json` in that batch.

It evaluates each of the 12 selected checkpoints once and creates:

```text
results/formal/<batch-id>/
├── test_metrics.csv
└── test_manifest.json
```

`final-test` prevents repeated evaluation of the same batch. The repository's formal batch has already been tested, so do not run this command again against `20260901T125812951478Z_53306c9967c7`.

Because `*.pt` is not committed, a fresh clone can inspect the committed historical test metrics but cannot reevaluate the historical checkpoints. Full reproduction of test evaluation requires retraining a new formal batch first.

### 8. Regenerate summaries and figures

```powershell
uv run python main.py analyze --batch results/formal/20260901T125812951478Z_53306c9967c7
```

This command reads only formal CSV and JSON artifacts. It does not access Fashion-MNIST, model checkpoints, or XPU. It validates the 4 × 3 matrix, all 30 epochs, best-validation epochs, and the final-test checkpoint mapping, then writes:

```text
results/formal/20260901T125812951478Z_53306c9967c7/analysis/
├── analysis_manifest.json
├── epoch_summary.csv
├── run_summary.csv
├── condition_summary.csv
└── figures/
    ├── training_dynamics.png
    ├── memorization_transition.png
    └── generalization_summary.png
```

This is the shortest path for reproducing the final tables and figures without retraining.

### 9. Run tests

```powershell
uv run pytest
```

The tests protect research-critical behavior: strict TOML configuration, the locked formal matrix, deterministic splitting and corruption, replacement labels that differ from originals, label provenance, metric calculations, fixed model capacity, CPU smoke execution, optional XPU smoke execution, run serialization, formal orchestration, and final-test isolation.

Tests do not run full formal training, and CI does not require XPU.

### 10. Run quality checks

```powershell
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

To apply Ruff formatting:

```powershell
uv run ruff format .
```

## Two levels of reproduction

### Reproduce figures and conclusions

```powershell
uv sync --frozen
uv run pytest
uv run python main.py analyze --batch results/formal/20260901T125812951478Z_53306c9967c7
```

This path uses committed per-epoch and final-test metrics. It requires no dataset, checkpoint, or GPU.

### Reproduce the full experiment from scratch

1. Run `uv sync --frozen`.
2. Use `prepare-data` to download Fashion-MNIST.
3. Run tests and CPU/XPU real-data smoke tests.
4. Run `formal` from clean, committed code.
5. Retain and commit the small formal CSV and manifest artifacts while keeping checkpoints local.
6. From a clean worktree, run `final-test` once on the new batch.
7. Run `analyze` to produce aggregate tables and figures.

Different hardware and low-level kernels may produce small numerical differences. The reproduction target is the same split and corruption, similar metrics, and the same overall pattern-learning → generalization-peak → memorization dynamics, not bitwise-identical CPU and XPU output.

## Formal artifacts and provenance

Formal batch: [`results/formal/20260901T125812951478Z_53306c9967c7`](results/formal/20260901T125812951478Z_53306c9967c7)

- Training Git commit: `53306c9967c701911cbed0287d61f17283e0bd2f`
- Evaluation Git commit: `b3735b1c1529f323c476a8b606721f6c72accbbb`
- Formal runs: 12
- Epochs per run: 30
- Training seeds per condition: 3
- Official-test samples per checkpoint: 10,000
- Aggregation: arithmetic mean and sample standard deviation (`ddof=1`)

Primary machine-readable artifacts:

- [`batch_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/batch_manifest.json): formal matrix, Git revision, configuration, and completion status;
- [`test_metrics.csv`](results/formal/20260901T125812951478Z_53306c9967c7/test_metrics.csv): official-test results for the 12 selected checkpoints;
- [`test_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/test_manifest.json): test dataset, environment, and training/evaluation revisions;
- [`epoch_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/epoch_summary.csv): dynamics aggregated by noise ratio and epoch;
- [`run_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/run_summary.csv): summary of all 12 formal runs;
- [`condition_summary.csv`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/condition_summary.csv): four-condition summary; and
- [`analysis_manifest.json`](results/formal/20260901T125812951478Z_53306c9967c7/analysis/analysis_manifest.json): analysis inputs, aggregation policy, source revisions, and figure inventory.

## Project structure

```text
001-label-noise-memorization/
├── configs/
│   ├── development.toml       Development-run configuration
│   └── formal.toml            Locked 4 × 3 formal matrix
├── label_noise_memorization/
│   ├── analysis.py            Formal validation, aggregation, and plotting
│   ├── cli.py                 Typer command-line interface
│   ├── config.py              Typed TOML loading and strict validation
│   ├── data.py                Splitting, label noise, and DataLoaders
│   ├── device.py              CPU/XPU device selection
│   ├── final_test.py          Isolated one-time official-test evaluation
│   ├── formal.py              Twelve-run formal orchestration
│   ├── metrics.py             Training and validation metrics
│   ├── model.py               Fixed SmallCNN
│   └── train.py               Training loop, checkpoints, and run artifacts
├── results/formal/            Formal CSV, manifests, summaries, and figures
├── tests/                     Research-critical unit and smoke tests
├── main.py                    CLI entry point
├── pyproject.toml             Project and dependency declaration
└── uv.lock                    Locked dependencies
```

Runtime data under `.data/`, development results, caches, and model checkpoints are not committed.

## Limitations

- Fashion-MNIST is the only dataset, so the same dynamics are not established elsewhere.
- The experiment uses one fixed small CNN and does not compare architectures or capacities.
- Synthetic symmetric noise does not represent class-dependent or instance-dependent real annotation errors.
- Three seeds per condition are enough for descriptive variation, not strong statistical inference.
- The schedule is fixed at 30 epochs; longer training could further change memorization.
- No robust losses, label correction, or sample-selection algorithms are compared.
- Small differences between the 10% and 20% conditions should not be interpreted as generally statistically significant.

## Conclusion

This experiment observes the expected pattern-learning → generalization-peak → noisy-label-memorization process. Increasing symmetric label noise moves the validation peak earlier and amplifies the loss of generalization during continued training. The model still learns useful shared structure from substantially corrupted data, but later training increasingly fits the artificial targets.

Higher noise does not make the model memorize every corrupted sample more completely within the fixed schedule, yet it causes greater aggregate generalization damage. Validation-selected early checkpoints substantially outperform late-training states, showing that a falling training loss does not imply continuing improvements in generalization.

The primary research question is answered within the declared scope. Model capacity, other datasets, and more realistic noise processes are possible follow-up experiments rather than requirements for completing Experiment 001.
