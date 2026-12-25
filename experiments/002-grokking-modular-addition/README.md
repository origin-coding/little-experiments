# 002 — Grokking on Modular Addition

English | [简体中文](README.zh-CN.md)

Full report: [English](REPORT.md) | [简体中文](REPORT.zh-CN.md)

> **Status: frozen (version 1.0, 2026-12-25).** The protocol was frozen before implementation and before any training run or test-set evaluation. Changes after freezing are recorded in [Protocol amendments](#protocol-amendments).

## Research question

> On the finite modular-addition task \(c = (a + b) \bmod 97\), does a small Transformer show delayed generalisation (grokking) when trained with weight decay, and does removing weight decay eliminate or delay that transition within a fixed training budget?

The question has two parts:

1. With `weight_decay = 1.0`, does the model reach near-perfect training accuracy early while validation accuracy is still far below its later level, and then later reach high validation accuracy after many more optimisation steps? How large is the delay?
2. With `weight_decay = 0.0` and everything else held fixed, is the same transition observed within the same budget?

## Background and motivation

Grokking is the phenomenon in which a model fits the training data early but generalises only after a long period of further optimisation (Power et al., 2022). It was reported on small algorithmic tasks such as modular arithmetic. Two kinds of solutions are often invoked: a memorising solution that is quick to find, and a more efficient rule-like solution that is learned more slowly. Weight decay is a common ingredient in grokking demonstrations, but it is not a universal requirement; the relevant question here is what happens under one fixed, clearly specified setting.

Modular addition is a useful first grokking experiment because the universe is finite, exhaustive, and noiseless:

- there are \(97^2 = 9{,}409\) ordered pairs \((a, b)\);
- the target is \(c = (a + b) \bmod 97\), with 97 possible answers;
- random guessing reaches about \(1/97 \approx 1.03\%\);
- with roughly 2.8k training pairs and a model with about 223k parameters, storing the training pairs is easy, while recovering the underlying rule is not.

There is therefore no label noise to control: the gap between training performance and held-out performance is the object of study.

### Reference setup

The configuration in this protocol is based on the public third-party reproduction [`porth-bot/grokking-transformer`](https://github.com/porth-bot/grokking-transformer) (MIT, accessed 2026-12-21). It is not our result and has not been peer-reviewed. Its README reports, for \(p = 97\), 30% training data, full-batch AdamW, learning rate \(10^{-3}\), and a one-layer Transformer:

- with weight decay 1.0, all five seeds reached 99.9% training accuracy at step 100 and 99% test accuracy at a median of 1,300 steps (range 1,200–1,900);
- with weight decay 0.0, no seed reached 99% test accuracy within the 25,000-step budget;
- test accuracy at the memorisation point was about 0.247, not near chance, and rose gradually during the delay;
- with 40% training data, weight decay 0.0 did grok, so "weight decay is necessary" is not a general claim.

The reference uses its held-out data as a test set and also bases early stopping on it. This experiment instead separates validation from test, fixes one shared data split across all runs, bases all monitoring and stopping on validation only, and treats the test set as a one-time confirmatory evaluation. The reference supplies a plausible configuration and expected scale; every number reported by this experiment will come from its own runs.

## Hypotheses

These expectations are recorded before any run.

- **H1 — weight decay 1.0.** Every training seed will reach at least 99.9% training accuracy early, while validation accuracy at that point is still substantially below 99%. Validation accuracy will later reach and sustain at least 99% at a strictly later step. Based on the reference, the expected order of magnitude is \(T_{\text{mem}} \approx 100\) steps, \(T_{\text{grok}} \approx 1{,}000\)–\(3{,}000\) steps, and a positive delay.
- **H2 — weight decay 0.0.** Every training seed will memorise the training set, but validation accuracy will stay below 99% through the 25,000-step budget. In other words, \(T_{\text{grok}}\) will be right-censored.

These are hypotheses, not requirements for success. A failure to observe grokking, or grokking in the zero-decay control, is a valid and reportable outcome. Hyperparameters will not be tuned to obtain the expected pattern.

## Experimental design

### Task and data

| Item | Value |
| --- | --- |
| Task | \(c = (a + b) \bmod 97\), with \(a, b, c \in \{0, \dots, 96\}\) |
| Full universe | all 9,409 ordered pairs \((a, b)\) |
| Input | token sequence `[a, b, =]`; digits use token IDs 0–96 and `=` uses token ID 97 |
| Output | 97-way distribution over \(c\) at the final (`=`) position |
| Loss | cross-entropy between the final-position logits and the target \(c\) |
| Noise | none; every target is exact |

Here \(a\) and \(b\) are the canonical residues in \(\{0, \dots, 96\}\), not arbitrary integers. The task input is the residue pair, so there are only \(97 \times 97 = 9{,}409\) distinct inputs and 97 possible outputs. For example, \(100\) and \(3\) denote the same input residue modulo 97. Generalising from these canonical residues to previously unseen integer magnitudes is a different task (length generalisation) and is outside this experiment; the original and this protocol's modular-addition task are defined on the finite residue table.

### Dataset files

The generated data snapshot lives in [`data/`](data/):

| File | Rows | Columns | Use |
| --- | ---: | --- | --- |
| [`train.csv`](data/train.csv) | 2,823 | `id,a,b,target` | gradient updates only |
| [`validation.csv`](data/validation.csv) | 941 | `id,a,b,target` | monitoring, events, early stopping |
| [`test.csv`](data/test.csv) | 5,645 | `id,a,b,target` | one-time final evaluation only |
| [`modular_addition_p97.csv`](data/modular_addition_p97.csv) | 9,409 | `id,a,b,target,split` | merged, shareable view of all three splits |
| [`manifest.json`](data/manifest.json) | — | — | split description, row counts, byte hashes (SHA-256) |

All files use UTF-8 encoding, LF newlines, and a header row. `id = a * 97 + b`. In the three split files rows are sorted by `id`; in the merged file rows are ordered `train`, `validation`, `test`, then by `id`. The merged file is a convenience export; the three split files are the inputs used for training and evaluation.

From this experiment directory, regenerate the snapshot or verify that the existing files are byte-identical to a fresh deterministic render:

```powershell
uv run python scripts/generate_data.py
uv run python scripts/generate_data.py --check
```

### Data profile and persistent tests

A lightweight, reproducible EDA lives in [`analysis/data_profile.md`](analysis/data_profile.md) (machine-readable: [`analysis/data_profile.json`](analysis/data_profile.json); figure: [`analysis/figures/target_distribution.png`](analysis/figures/target_distribution.png)). It is generated only from the CSV files and does not alter the split. Findings from the fixed `data_seed = 2025` split:

- The full 9,409-row table is exactly balanced: every target class occurs 97 times. The random split introduces finite-sample imbalance: training has 19–40 examples per target (mean 29.10), validation has 3–19 (mean 9.70; target 65 has only 3, target 34 has 19), and test has 40–70 (mean 58.20).
- Every operand value `0..96` is present in every split, but counts vary: validation has some operand values appearing only 2–4 times as `a` or `b`.
- Modular addition is commutative. Among off-diagonal examples, the reversed pair `(b, a)` is also in the training split for 30.52% of training examples (426 of 4,656 unordered pairs have both orientations), 29.63% of validation examples, and 29.77% of test examples. This is task symmetry, not train/test overlap.
- Majority-class accuracy on the training/validation/test splits is 1.42% / 2.02% / 1.24%, against random guessing 1.03%. The validation class counts are small, so the primary metric is overall accuracy; per-class validation accuracy is not interpreted.

Persistent tests in [`tests/test_data.py`](tests/test_data.py) and [`tests/test_data_profile.py`](tests/test_data_profile.py) independently read the CSVs and lock down pair coverage, label formula, split membership, ordering, byte hashes, manifest contents, and EDA artifact freshness. Run them and the freshness checks with:

```powershell
uv run pytest
uv run python scripts/analyze_data.py --check
```

### Data split and isolation

The full set of 9,409 indices is shuffled with Python's `random.Random(2025).shuffle` and divided into consecutive slices:

| Role | Examples | Fraction | Use |
| --- | ---: | ---: | --- |
| Training | 2,823 | 30.0% | gradient updates only |
| Validation | 941 | 10.0% | event detection, monitoring, early stopping, pilot success check |
| Test | 5,645 | 60.0% | one-time final evaluation only |

The dataset is not sampled anew for each run. All 9,409 pairs, their targets, and their split are deterministic functions of the task and `data_seed`: a run regenerates the same arrays or reads a cached copy and verifies the same digest. `data_seed = 2025` defines the split once; no run draws new examples or reshuffles them. The three sets are disjoint and exhaustive, and all 97 possible targets occur in each set. The implementation commits a small split manifest with the index list or its SHA-256 digest, records the digest in every run manifest, and pins it in tests.

Validation is the only held-out set visible during development and training. The test set must not influence the configuration, training duration, early stopping, checkpoint choice, or the decision to continue. It is opened once by the final-test step after formal training and the analysis plan are frozen; see [Procedure](#procedure).

### Model

One fixed, small, decoder-only Transformer:

| Component | Setting |
| --- | --- |
| Layers | 1 |
| Residual width `d_model` | 128 |
| Attention heads | 4 (`d_head = 32`) |
| MLP width `d_mlp` | 512, GELU activation |
| Normalisation | pre-LayerNorm in the block, final LayerNorm before the output head |
| Embeddings | learned token embeddings (98 tokens) plus learned position embeddings (sequence length 3) |
| Output head | linear projection from 128 to 97 answer classes at the `=` position |
| Bias and dropout | dropout 0.0; attention projections and output head without bias; MLP projections with bias |
| Initialisation | weight matrices and embeddings from \(N(0, 0.02^2)\), biases zero, LayerNorm scale 1 and shift 0 |
| Trainable parameters | 223,360 |

Attention uses PyTorch's `F.scaled_dot_product_attention` with `is_causal=True` and `dropout_p=0.0`; the surrounding projections, residual block, and MLP are explicit PyTorch modules. No architecture comparison is part of this experiment. The model is trained from random initialisation; there is no pretraining, data augmentation, or auxiliary objective. The 223,360-parameter size is deliberate: it matches the working reference configuration and is large enough to store about 2.8k training pairs, while remaining small enough for rapid full-batch steps. It is not claimed to be minimal or optimal, and model size is not varied here; larger models are a separate question.

### Optimisation and training schedule

| Item | Setting |
| --- | --- |
| Optimizer | AdamW (decoupled weight decay) |
| Learning rate | \(10^{-3}\), constant |
| AdamW betas | (0.9, 0.98); default epsilon |
| Weight decay | the independent variable: 0.0 or 1.0, applied to all trainable parameters |
| Batch | full batch: all 2,823 training pairs every step |
| Maximum budget | 25,000 optimizer updates |
| Gradient clipping / warm-up / schedule | none |
| Other regularisers | none (dropout is 0.0) |
| Evaluation | at step 0 and after every 100 optimizer updates on the training and validation sets |

An optimizer step means one full-batch parameter update. At each evaluation the protocol logs:

- training cross-entropy loss and training accuracy;
- validation cross-entropy loss and validation accuracy;
- total \(L_2\) norm of all trainable parameters (a secondary diagnostic).

Training stops early after an evaluation in which validation accuracy has been at least 99.9% in five consecutive evaluations. This rule uses the validation set only. A run that never satisfies it continues to step 25,000. Evaluation never updates model parameters.

### Resumable training and run state

Every run is a resumable job. A pause or interruption must not restart training from step 0.

- After every evaluation (at most 100 optimizer updates after the previous save), the trainer atomically writes a local checkpoint containing the completed step, model parameters, full AdamW optimizer state (moments and step counters), RNG state, early-stopping streak, event state (\(T_{\text{mem}}\), \(T_{\text{grok}}\)), and accumulated metric rows.
- The checkpoint also stores a configuration fingerprint, data-split digest, code revision, and environment/device information. A restart refuses to resume if any of these differs from the current run.
- Checkpoints and partial logs live in a Git-ignored local directory and are never committed. Saves go to a temporary file and are moved into place atomically, so an interrupted save cannot destroy the previous valid checkpoint.
- A hard interruption repeats at most the optimizer steps since the last evaluation; a clean interruption requests a save at the next safe point. On restart the trainer restores model, optimizer and counters and continues from the saved step, without resetting parameters, Adam moments, early-stopping streak, or recorded events.
- Metric rows are derived from saved state so a resumed run has no duplicate or missing evaluation steps.
- The formal orchestrator is idempotent and resumable: completed runs are skipped, an unfinished run continues from its latest checkpoint, and not-yet-started runs begin normally. The pilot and final-test paths apply the same checkpoint compatibility checks where relevant.

### Independent variable and repetitions

| Role | Values |
| --- | --- |
| Independent variable | `weight_decay` \(\in \{0.0, 1.0\}\) |
| Formal training seeds | `train_seed` \(\in \{0, 1, 2\}\) |
| Data seed | `data_seed = 2025`, fixed for all runs |
| Formal runs | 2 weight-decay conditions × 3 training seeds = 6 |

`train_seed` controls model initialisation and any other training randomness. With a full batch and no dropout, it effectively changes initialisation. Data split and label construction are shared by all runs, so differences between conditions and seeds cannot come from different data. The only intended contrast is `weight_decay = 1.0` versus `0.0`; no architecture, loss-function, optimizer, or learning-rate comparison is part of this experiment.

All formal runs use the same software environment and the same compute device. The preferred device is the available Intel XPU with the locked PyTorch build; if it is unstable or unavailable, CPU is used. The device is chosen during the pilot, recorded in every manifest, and never mixed within the formal comparison.

### Fixed configuration summary

```toml
[task]
modulus = 97
operation = "add"

[data]
data_seed = 2025
train_size = 2823
validation_size = 941
test_size = 5645

[model]
layers = 1
d_model = 128
n_heads = 4
d_mlp = 512
dropout = 0.0

[training]
train_seeds = [0, 1, 2]
max_steps = 25000
eval_every = 100
full_batch = true

[optimization]
optimizer = "adamw"
learning_rate = 0.001
betas = [0.9, 0.98]
weight_decays = [0.0, 1.0]
```

## Environment

This experiment is an independent uv-managed Python project. Its dependencies are declared in [`pyproject.toml`](pyproject.toml), pinned in [`uv.lock`](uv.lock), and the interpreter is pinned in [`.python-version`](.python-version). Run commands from this experiment directory:

```powershell
uv sync --frozen
uv run python scripts/generate_data.py --check
```

The synced development environment (2026-12-25) is:

```text
uv            0.14.0
Python        3.14.11
PyTorch       2.16.0+xpu
triton-xpu    3.9.1
Device        Intel(R) Arc(TM) Pro 140T GPU (32GB)
```

`torch` and `triton-xpu` are resolved from the explicit PyTorch XPU index declared in `pyproject.toml`. CPU is a supported fallback; CUDA is not required. `xpu.is_available()` and one XPU device were verified for the environment above. Future formal runs must still record the exact environment and device in each manifest.

## Commands and resumability

Run all commands from this experiment directory. Every training parameter lives in the TOML files under `configs/`; the command line only chooses the command, config file, and optionally a device.

```powershell
uv run python main.py --help
uv run python main.py smoke --config configs/pilot.toml --device auto --steps 3
uv run python main.py pilot --config configs/pilot.toml --device auto
uv run python main.py formal --config configs/formal.toml --device auto
uv run python main.py final-test --batch-dir results/formal/<batch-id>
uv run python main.py analyze --batch-dir results/formal/<batch-id>
uv run pytest
```

- `smoke` runs a few real-data forward/backward/AdamW steps without writing artifacts and without loading the test split.
- `pilot` and `formal` are resumable batches. The batch directory is deterministic: its ID combines the Git revision, the Python source digest, the configuration fingerprint, and the resolved device. Rerunning the same command after a pause resumes unfinished runs from their latest checkpoint and skips completed runs. A changed config/code/device produces a different batch (or is refused when an existing fingerprint mismatches).
- Checkpoints, optimizer state, RNG state, and partial logs live under Git-ignored `checkpoints/<kind>/<batch-id>/<run-id>/`. Small `metrics.csv` and `manifest.json` artifacts live under `results/<kind>/<batch-id>/<run-id>/`.
- During training, the first Ctrl+C requests a pause: the loop finishes the current interval to the next scheduled evaluation, writes the checkpoint, and returns. Rerunning the same command resumes from that point. A second Ctrl+C aborts immediately; the last valid checkpoint remains intact.
- `formal` and `final-test` refuse to run on a dirty Git worktree. `final-test` requires all formal runs to be complete and refuses to run a second time. `analyze` requires `test_metrics.csv` and generates summary tables and figures from the committed metrics.

Implementation and run status (2026-12-25): the pipeline is implemented and tested; the pilot, all six formal runs, the one-time final test, and the analysis have been completed. See [Results](#results-formal-batch-724959df-306c99f3-f189d27b).

## Results (formal batch `724959df-306c99f3-f189d27b`)

The pilot passed its pre-declared criterion on seed 100 with weight decay 1.0: `T_mem = 100`, `T_grok = 1500`, delay 1400 steps. The formal batch then ran all six runs from clean revision `724959df27d03df182fa8566bce96157c695acaa` on Intel XPU with 223,360 parameters. Tables and figures are in [`analysis/summary.md`](results/formal/724959df-306c99f3-f189d27b/analysis/summary.md); the one-time test results are in [`test_metrics.csv`](results/formal/724959df-306c99f3-f189d27b/test_metrics.csv).

| weight_decay | seed | steps | T_mem | T_grok | delay | val@T_mem | final val | test@T_mem | final test |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0 | 25,000 | 100 | >25,000 | — | 16.79% | 29.54% | 17.11% | 29.76% |
| 0.0 | 1 | 25,000 | 100 | >25,000 | — | 26.78% | 31.77% | 27.40% | 31.53% |
| 0.0 | 2 | 25,000 | 100 | >25,000 | — | 29.65% | 51.97% | 30.20% | 55.27% |
| 1.0 | 0 | 2,400 | 100 | 1,900 | 1,800 | 17.22% | 100.00% | 17.48% | 100.00% |
| 1.0 | 1 | 2,200 | 100 | 1,600 | 1,500 | 26.89% | 100.00% | 27.90% | 100.00% |
| 1.0 | 2 | 1,500 | 100 | 900 | 800 | 29.86% | 100.00% | 30.36% | 100.00% |

- All six runs memorised the training set by step 100. At that point validation accuracy was only 16.79–29.86% and test accuracy 17.11–30.36%, so early training accuracy did not imply generalisation.
- With `weight_decay = 1.0`, all three seeds grokked: `T_grok` was 900, 1,600 and 1,900 steps (median 1,600), and the delay after `T_mem` was 800, 1,500 and 1,800 steps (median 1,500). All three final validation and test accuracies were 100%. Validation early-stopping ended these runs at 2,400, 2,200 and 1,500 steps.
- With `weight_decay = 0.0`, no seed reached 99% validation accuracy within 25,000 steps (three right-censored runs). Final validation accuracy was 29.54%, 31.77% and 51.97%; final test accuracy was 29.76%, 31.53% and 55.27%. Seed 2 improved furthest but stayed far below the 99% criterion.
- As a secondary observation, the total parameter L2 norm of the zero-decay runs grew to about 1,018–1,117 by the end, versus 25.22–30.67 for the decayed runs. This is descriptive only; no internal mechanism is inferred.
- Thus **H1 and H2 are supported within the frozen protocol**: in this setting, delayed generalisation appeared after memorisation in every weight-decay-1.0 run and did not reach the declared 99% criterion in any zero-decay run within budget. The confirmatory test set showed the same pattern and was not used for any selection decision.

These are three seeds for one modulus, one fixed split, one small architecture, and two weight-decay levels. The numbers are descriptive; no significance test is claimed. In particular, the zero-decay result is conditional on 30% training data and a 25,000-step budget, not a universal claim that grokking requires weight decay. Definitions, scope, and limitations are those of the frozen protocol above.

## Events and metrics

Let \(s \in \{0, 100, 200, \dots, 25{,}000\}\) be a step at which the model is evaluated. Step 0 is the initial model. Let \(\mathrm{train\_acc}(s)\) and \(\mathrm{val\_acc}(s)\) be accuracies over the complete training and validation sets.

- **Memorisation time \(T_{\text{mem}}\):** the smallest evaluated step \(s\) with \(\mathrm{train\_acc}(s) \ge 0.999\). Undefined if never reached.
- **Grokking time \(T_{\text{grok}}\):** the smallest evaluated step \(s \ge T_{\text{mem}}\) such that validation accuracy is at least 99% at two consecutive evaluations. The reported time is the first of those two evaluations. If the condition is never met by step 25,000, \(T_{\text{grok}}\) is right-censored and reported as \(> 25{,}000\) steps.
- **Delay:** \(D = T_{\text{grok}} - T_{\text{mem}}\) in optimizer steps (reported only when both events exist). The ratio \(T_{\text{grok}} / T_{\text{mem}}\) is reported as a secondary scale-free description.
- **Validation accuracy at memorisation:** \(\mathrm{val\_acc}(T_{\text{mem}})\). This is central to the claim that early training performance does not imply early generalisation.

Primary per-run results are \(T_{\text{mem}}\), \(T_{\text{grok}}\) (or censored), \(D\), validation accuracy at \(T_{\text{mem}}\), and final validation accuracy. Full logged curves are kept for all runs. Secondary summaries include training/validation loss, weight norm, peak validation accuracy, and threshold sensitivity (first validation accuracy ≥ 90%, 95%, 99%). Thresholds are fixed conventions, not discoveries.

For each condition with three seeds, report every seed's value and the median with the full range. Because there are only three seeds, no hypothesis test or formal significance claim will be made from these data.

### Test-set endpoints

Only two checkpoints per run, selected without reference to the test set, are retained for the final test evaluation:

- **M (memorisation) checkpoint:** the parameters at evaluation step \(T_{\text{mem}}\), selected by the training-accuracy rule only;
- **F (final) checkpoint:** the parameters at the last evaluation of the run, after early stopping or at step 25,000.

After all formal runs are complete and committed, a separate final-test command evaluates these checkpoints once on the 5,645 test pairs and writes test loss and accuracy. Test accuracy at F is the confirmatory generalisation endpoint; test accuracy at M describes whether the memorising checkpoint was already generalising. The test set is never used for tuning, early stopping, seed choice, or choosing between weight-decay conditions.

## Procedure

### Stage 0 — protocol review and freeze

Review this document, resolve open choices, and mark the protocol **frozen**. Any later change is recorded in the [protocol amendments](#protocol-amendments) section with its reason and is made before the affected data are inspected, except for bug fixes described below.

### Stage 1 — implementation, tests, and smoke test

Implement the task, deterministic split, model, training loop, metrics, manifests, final-test gate, and analysis in an independent experiment directory. The tests must cover at least:

- label correctness \((a+b) \bmod 97\) over all pairs;
- split sizes, disjointness, exhaustiveness, determinism, and class coverage;
- data-role separation and prohibition of test access during training/pilot;
- model parameter count and output shape;
- accuracy and loss calculation against a hand-checked example;
- the event definitions for memorisation, two-consecutive-evaluation grokking, censorship, and delay;
- that AdamW receives weight decay 1.0 for the main condition and 0.0 for the control while all other settings match;
- atomic checkpoint save/load and exact interruption/resume equivalence on CPU: an interrupted-and-resumed run must match an uninterrupted run in parameters, optimizer state, logged metrics, and event times; a mismatched configuration or revision must be refused, and completed runs must be skipped;
- a short CPU smoke test covering forward, loss, backward, optimizer step, evaluation, and serialisation.

The full 25,000-step formal budget is never run in the test suite.

### Stage 2 — pilot

After tests pass, run one pilot with `train_seed = 100` (not used in formal runs), `weight_decay = 1.0`, the same data and model configuration, and a maximum of 10,000 steps. The pilot's early-stopping rule is the same as the formal rule. It uses only training and validation data; the test set remains unopened.

The pilot is successful if \(T_{\text{mem}}\) exists and validation accuracy later reaches at least 99% for two consecutive evaluations. It also records its wall-clock time so that the formal-run cost can be estimated before the matrix is launched. If the transition does not appear, look only for implementation errors and compare data/model/training against the specification. Fixes must be committed and the pilot rerun. Hyperparameters are not to be tuned. If the transition is still absent after implementation is verified, record the negative result and stop; do not turn the pilot into a hyperparameter search.

### Stage 3 — formal runs

When the implementation passes tests and the pilot succeeds:

1. Commit the implementation and configurations; record the Git revision and verify the worktree is clean.
2. Run the fixed 2 × 3 matrix with the same code revision and device.
3. Save per-run manifests containing the Git revision, environment, device, data-split digest, seeds, full configuration, step budget, early-stop rule, and artifact paths.
4. Commit the small per-run CSV and manifest artifacts; keep model checkpoints local and ignored by Git.

If a result-affecting bug is found after some formal runs, fix it, commit the fix, invalidate all affected runs, and rerun the affected comparison group from the new revision. Results from materially different revisions are not combined.

### Stage 4 — one-time final test

After all six formal runs finish and their metrics/manifests are committed with a clean worktree, run the locked final-test command. It loads each run's M and F checkpoints, evaluates both once on the test set, and writes `test_metrics.csv` and `test_manifest.json`. The command refuses to run twice for the same batch. No design or analysis decision may depend on the returned test values.

### Stage 5 — analysis and report

Regenerate all summary tables and figures from committed per-step metrics (no retraining). Report the full training/validation trajectories for both conditions, per-seed \(T_{\text{mem}}\), \(T_{\text{grok}}\), \(D\), the validation accuracy at memorisation, and final validation and test accuracy. Finish with a REPORT that states results, limitations, and a conclusion. A negative or mixed outcome completes the experiment just as a clean replication does.

## Analysis plan

Planned figures and tables, generated from committed CSV files:

1. **Training and validation accuracy versus step**, one panel per condition, showing every seed (and optionally the per-condition median), with the 99% validation line marked.
2. **Event timeline:** for each run, the step of memorisation and grokking (or a right-censored marker at 25,000), making the delay visible per seed.
3. **Loss and weight norm versus step** as secondary diagnostics.
4. **Summary table:** per condition and seed, \(T_{\text{mem}}\), \(T_{\text{grok}}\), \(D\), validation accuracy at \(T_{\text{mem}}\), final validation accuracy, final test accuracy, and final test accuracy at M.

Interpretation is set in advance:

- A run exhibits the behavioural pattern if \(T_{\text{mem}}\) exists and \(T_{\text{grok}}\) exists with \(T_{\text{grok}} > T_{\text{mem}}\).
- H1 is supported if all three weight-decay-1.0 runs exhibit the pattern; partial support is reported if only one or two do.
- H2 is supported if \(T_{\text{grok}}\) is right-censored at 25,000 for all three weight-decay-0.0 runs. If any zero-decay run reaches the grokking criterion, that is reported prominently as a failure of the control expectation.
- If weight-decay-1.0 runs fail to generalise within budget, the configuration is reported as not reproducing grokking; it is not rescued by post-hoc tuning.
- Even when the expected pattern appears, the conclusion is restricted to this task, modulus, split, architecture, seed sample, and budget. Weight decay will not be described as a universal cause or requirement of grokking.

## Limitations

- Only one modulus (\(p=97\)), one architecture, one fixed train/validation/test split, and three training seeds are used. Results are descriptive and have limited statistical precision.
- Weight decay has only two levels. The experiment can compare "off" with one commonly used strength; it cannot estimate a dose-response relationship or a threshold.
- The no-decay control is specific to 30% training data and a 25,000-step budget. Prior work reports grokking without weight decay at a higher training fraction, so "weight decay is required" is not a general conclusion.
- Only behavioural metrics are collected. No Fourier analysis or mechanistic read-out identifies the algorithm the model uses.
- Evaluation is every 100 steps, so event times are quantised to that grid. The 99.9% and 99% thresholds are conventions; validation accuracy is measured on 941 examples and carries sampling noise.
- The reference architecture uses LayerNorm and GELU and is not identical to the original paper's interpretability setup. Results are not a bit-for-bit replication, especially across hardware.
- Early stopping after sustained 99.9% validation accuracy means very long post-grokking training (and anti-grokking) is outside the observation window.

## Out of scope

Anti-grokking; mechanistic interpretability or Fourier circuits; other operations, moduli, datasets, architectures, optimizers, learning-rate schedules, or regularisers; dose-response sweeps of weight decay; hyperparameter search; repeated extension of the training budget; and reusable framework infrastructure. Any of these is a possible separate experiment.

## Completion criteria

The experiment is complete when:

1. this protocol is frozen and recorded;
2. implementation tests and a real-data smoke test pass;
3. the pilot and the six formal runs are completed or a documented failure is recorded under the stopping rules;
4. all formal runs belong to one committed code revision, support interruption and exact resumption without resetting the model, optimizer, or counters, and have manifests and environment recorded;
5. the test set is evaluated once under the isolated final-test rule;
6. per-step metrics, summaries, figures, and manifests are committed;
7. the README/REPORT states results (including unexpected or negative outcomes), limitations, and a conclusion;
8. the primary research question is answered as far as the declared scope allows.

## Protocol amendments

| Version | Date | Change |
| --- | --- | --- |
| 1.0 | 2026-12-25 | Initial protocol frozen before implementation, pilot, and formal runs. No changes to the original design. |

## References

- Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177.
- Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress Measures for Grokking via Mechanistic Interpretability.* arXiv:2301.05217.
- Liu, Z., Michaud, E. J., & Tegmark, M. (2023). *Omnigrok: Grokking Beyond Algorithmic Data.* arXiv:2210.01117.
- [`porth-bot/grokking-transformer`](https://github.com/porth-bot/grokking-transformer), third-party reproduction used as a configuration reference; accessed 2026-12-21.
