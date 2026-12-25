# Grokking on Modular Addition: Delayed Generalization and the Role of Weight Decay

English | [简体中文](REPORT.zh-CN.md)

Protocol: [README.md](README.md) | [简体中文](README.zh-CN.md)

## Abstract

This experiment studies delayed generalization (grokking) on finite modular addition, \(c = (a + b) \bmod 97\), using a one-layer decoder-only Transformer with 223,360 trainable parameters. All 9,409 residue pairs were divided by a fixed seed into 2,823 training, 941 validation, and 5,645 test examples. Models were trained full-batch with AdamW, learning rate \(10^{-3}\), and a budget of 25,000 optimizer updates. The single experimental variable was weight decay: 0.0 versus 1.0, with three training seeds per condition.

In every run, training accuracy reached 99.9% by step 100 while validation accuracy was only 16.79–29.86%. With weight decay 1.0, all three seeds later reached the validation grokking criterion; `T_grok` was 900, 1,600, and 1,900 steps (median 1,600), corresponding to delays of 800, 1,500, and 1,800 steps after memorization. Their final validation and test accuracies were all 100%. With weight decay 0.0, no seed reached the 99% validation criterion within 25,000 steps; final validation accuracy was 29.54–51.97% and final test accuracy was 29.76–55.27%. Within the frozen scope, hypotheses H1 and H2 were supported: weight decay 1.0 was associated with delayed generalization after memorization, while weight decay 0.0 did not produce the transition within budget. These are descriptive results from three seeds, one split, one modulus, one architecture, and two weight-decay levels.

## 1. Background and motivation

Grokking is the phenomenon in which a model fits its training data quickly, yet generalization appears only after many additional optimization steps (Power et al., 2022). Small algorithmic tasks such as modular arithmetic provide a clean setting for studying this gap: the data are noiseless, the universe is finite, and chance accuracy is unambiguous.

Weight decay is commonly used in grokking demonstrations, but it is not a universal requirement. A public third-party reproduction, [`porth-bot/grokking-transformer`](https://github.com/porth-bot/grokking-transformer), reports that at \(p = 97\), 30% training data and a 25,000-step budget, weight decay 1.0 grokked in all five seeds while weight decay 0.0 did not; it also reports that weight decay 0.0 *does* grok at 40% training data. This experiment is a small, independent behavioral replication and controlled comparison, not a new mechanism claim. In contrast to the reference, the present setup keeps a separate validation split, uses validation only for monitoring and early stopping, and opens the test split once after all design decisions are fixed.

The motivating questions are deliberately narrow. First, can the delayed transition be observed under a fixed, documented data split and a strict train/validation/test separation? Second, holding everything else fixed, what changes when weight decay is switched from 1.0 to 0.0?

## 2. Research question, hypotheses, and scope

### 2.1 Research question

> On the finite modular-addition task \(c = (a + b) \bmod 97\), does a small Transformer show delayed generalization (grokking) when trained with weight decay, and does removing weight decay eliminate or delay that transition within a fixed training budget?

### 2.2 Hypotheses

- **H1 (weight decay 1.0):** every training seed reaches at least 99.9% training accuracy early while validation accuracy is still substantially below 99%; validation accuracy later reaches and sustains at least 99% at a strictly later step.
- **H2 (weight decay 0.0):** every training seed memorizes the training set, but validation accuracy remains below 99% through the 25,000-step budget; `T_grok` is therefore right-censored.

These were expectations, not requirements for success. Negative or mixed outcomes would also have completed the experiment.

### 2.3 Scope

The experiment varies only decoupled weight decay, with values 0.0 and 1.0. It does not vary the architecture, optimizer, learning rate, loss function, modulus, training fraction, or noise process, and it does not perform internal mechanism analysis. Those are separate questions.

## 3. Experimental design

The complete protocol was frozen as version 1.0 on 2026-12-25 before implementation and before any run. The authoritative document is [README.md](README.md); the main design points are summarized here.

### 3.1 Task and data

Inputs \(a, b\) are canonical residues in \(\{0, \dots, 96\}\); the target is \(c = (a + b) \bmod 97\). There are \(97^2 = 9{,}409\) ordered pairs and 97 possible answers. Each input is the token sequence `[a, b, =]`, where digits use token IDs 0–96 and `=` uses ID 97. The loss is cross-entropy on the 97-way output at the final position. There is no noise, augmentation, or auxiliary target. Random guessing gives \(1/97 \approx 1.03\%\).

The 9,409 indices were shuffled with Python's `random.Random(2025).shuffle` and cut into contiguous slices. Every run used the same split (`data_seed = 2025`):

| Role | Examples | Fraction | Use |
| --- | ---: | ---: | --- |
| Training | 2,823 | 30.0% | gradient updates only |
| Validation | 941 | 10.0% | event detection, monitoring, early stopping |
| Test | 5,645 | 60.0% | one-time final evaluation only |

All three sets are disjoint and exhaustive, and all 97 target classes occur in each. The generated CSV files, SHA-256 hashes, and generator tests are committed under `data/` and `scripts/`. A lightweight EDA in [`analysis/data_profile.md`](analysis/data_profile.md) notes that the full table is exactly balanced (97 examples per target), whereas the random split leaves per-target counts of 19–40 in training, 3–19 in validation, and 40–70 in test. Among off-diagonal examples, the reversed pair `(b, a)` is also in training for 30.52% of training, 29.63% of validation, and 29.77% of test examples. These are properties of the fixed random split, not train/test overlap. Because per-class validation counts are small, the primary analysis uses overall accuracy only.

### 3.2 Model

The model is a one-layer decoder-only Transformer:

| Component | Setting |
| --- | --- |
| Layers | 1 |
| Residual width `d_model` | 128 |
| Attention heads | 4 (`d_head = 32`) |
| MLP | width 512, GELU, bias |
| Normalization | pre-LayerNorm in the block and final LayerNorm |
| Embeddings | learned token embeddings (98 tokens) + learned position embeddings (length 3) |
| Attention | PyTorch `F.scaled_dot_product_attention(..., is_causal=True, dropout_p=0.0)` |
| Output head | linear projection to 97 classes at the `=` position |
| Dropout | 0.0 |
| Initialization | weights and embeddings from \(N(0, 0.02^2)\), zero biases, LayerNorm scale 1 / shift 0 |
| Trainable parameters | 223,360 |

No dropout, BatchNorm, pretraining, or data augmentation is used. The attention projections and output head have no bias; the MLP projections do. The architecture is matched to the reference configuration documented in the protocol, with the attention kernel delegated to PyTorch's SDPA implementation.

### 3.3 Optimization

| Item | Setting |
| --- | --- |
| Optimizer | AdamW (decoupled weight decay) |
| Learning rate | \(10^{-3}\), constant |
| Betas; epsilon | (0.9, 0.98); \(10^{-8}\) |
| Weight decay | 0.0 or 1.0, applied to all trainable parameters |
| Batch | full batch of all 2,823 training pairs per step |
| Maximum updates | 25,000 optimizer steps |
| Warm-up, schedule, gradient clipping | none |
| Evaluation | step 0 and every 100 updates, on training and validation sets |

Each evaluation logs training/validation cross-entropy loss and accuracy and the total \(L_2\) norm of trainable parameters. Training stops early after validation accuracy has been at least 99.9% for five consecutive evaluations; this rule uses validation only. A run that never meets it continues to step 25,000. The test set is never loaded by the training loop.

### 3.4 Independent variable and repetitions

`weight_decay` is the only deliberately varied training factor. Each condition was run with `train_seed` 0, 1, and 2, giving a fixed 2 × 3 matrix of six runs. For a given seed, both decay conditions start from the same initial weights; the seed controls initialization (and any other training randomness). There is no data-order randomness because training is full-batch and dropout is zero. All formal runs used the same data split, software environment, and Intel XPU device.

### 3.5 Metrics and event definitions

Let \(s \in \{0, 100, 200, \dots, 25{,}000\}\) be an evaluated optimizer step.

- **Memorization time \(T_{\text{mem}}\):** the smallest evaluated step with training accuracy \(\ge 0.999\).
- **Grokking time \(T_{\text{grok}}\):** the first step of two consecutive evaluations with validation accuracy \(\ge 0.99\), provided that first step is at or after \(T_{\text{mem}}\). If the condition is never met by step 25,000, it is right-censored and reported as \(>25{,}000\).
- **Delay:** \(D = T_{\text{grok}} - T_{\text{mem}}\) in optimizer steps, when both events exist.
- **Validation accuracy at memorization:** validation accuracy at \(T_{\text{mem}}\).

The primary results are per-run \(T_{\text{mem}}\), \(T_{\text{grok}}\), delay, validation accuracy at \(T_{\text{mem}}\), and final validation accuracy. With three seeds per condition, values are reported per seed and as median with full range; no significance test is claimed.

### 3.6 Checkpoints and one-time test evaluation

Two checkpoints per run are retained for the final test: the **M checkpoint** at \(T_{\text{mem}}\), selected only by the training-accuracy rule, and the **F checkpoint** at the last evaluation (after early stopping or at the budget). After all formal runs finished and their artifacts were committed at a clean Git revision, a separate locked command evaluated each M and F checkpoint once on the 5,645 test pairs. The test set did not influence training, stopping, checkpoint choice, or seed selection. The command refuses to run again for the same batch.

### 3.7 Pilot, protocol freeze, and execution

The protocol was frozen before implementation. After 27 tests passed and short CPU/XPU smoke checks succeeded, a single pilot was run with `train_seed = 100`, `weight_decay = 1.0`, and a 10,000-step cap. The pilot memorized at step 100 (validation accuracy 27.10%) and reached `T_grok = 1500` (validation accuracy 99.68% at step 1500 and 99.79% at step 1600), a delay of 1,400 steps; validation accuracy reached 100% at step 1700 and early stopping ended the run at step 2100. This met the pre-declared pilot criterion. The pilot used no test data.

The six formal runs then ran from clean revision `724959df27d03df182fa8566bce96157c695acaa` (implementation and pilot commit `724959d`) on Intel XPU. The one-time test command ran at clean revision `85e918d6b9b59f9246939425896c7deb7722875b` and recorded the checkpoints and data hashes in `test_manifest.json`. Analysis tables and figures were generated only from committed per-step metrics, manifests, and test metrics.

## 4. Results

### 4.1 Formal batch integrity

The formal batch `724959df-306c99f3-f189d27b` completed all six planned runs: two weight-decay conditions × three training seeds. Every run has 251 or fewer evaluation rows (step 0 through its stopping step), a completed manifest, and M and F checkpoints. The batch manifest records a clean worktree, the data digest, and the device. The final test produced 12 rows (six runs × M/F checkpoints) in one pass; a repeat run for this batch is refused by design.

### 4.2 Training and validation results

![Training and validation accuracy curves, all six formal runs](results/formal/724959df-306c99f3-f189d27b/analysis/figures/accuracy_curves.png)

*Figure 1. Training accuracy (left) and validation accuracy (right) for both weight-decay conditions and all three seeds. The x-axis is symlog so early steps and the 25,000-step budget are both visible. Circles mark `T_mem`; diamonds mark `T_grok`.*

| weight_decay | seed | steps | T_mem | T_grok | delay | val@T_mem | final val | test@M | final test |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0 | 25,000 | 100 | >25,000 | — | 16.79% | 29.54% | 17.11% | 29.76% |
| 0.0 | 1 | 25,000 | 100 | >25,000 | — | 26.78% | 31.77% | 27.40% | 31.53% |
| 0.0 | 2 | 25,000 | 100 | >25,000 | — | 29.65% | 51.97% | 30.20% | 55.27% |
| 1.0 | 0 | 2,400 | 100 | 1,900 | 1,800 | 17.22% | 100.00% | 17.48% | 100.00% |
| 1.0 | 1 | 2,200 | 100 | 1,600 | 1,500 | 26.89% | 100.00% | 27.90% | 100.00% |
| 1.0 | 2 | 1,500 | 100 | 900 | 800 | 29.86% | 100.00% | 30.36% | 100.00% |

*Table 1. Per-run results. `val@T_mem` and `test@M` are validation/test accuracy at the memorization checkpoint; `final test` uses the F checkpoint. The M checkpoint is step 100 in every run.*

All six runs reached 99.9% training accuracy at step 100. At that point validation accuracy was 16.79–29.86% and test accuracy 17.11–30.36%, far below the final 100% in the weight-decay-1.0 condition and far above the 1.03% random baseline. Thus the model was already learning some task structure at memorization, but early training saturation did not imply near-perfect held-out performance.

![Event timeline for all six runs](results/formal/724959df-306c99f3-f189d27b/analysis/figures/event_timeline.png)

*Figure 2. `T_mem` (circle) and `T_grok` (diamond) for each run. The three zero-decay runs never reach the validation grokking criterion and are right-censored at the end of the 25,000-step budget; the label reports their final validation accuracy.*

**Weight decay 1.0.** All three seeds grokked. `T_grok` was 900, 1,600, and 1,900 steps (median 1,600; range 900–1,900), giving delays of 800, 1,500, and 1,800 steps (median 1,500; range 800–1,800). Validation early stopping ended the runs at 2,400, 2,200, and 1,500 steps. Final validation accuracy and final test accuracy were 100% in all three seeds; final validation loss was \(1.17\times10^{-3}\), \(2.52\times10^{-4}\), and \(3.81\times10^{-3}\), respectively.

**Weight decay 0.0.** All three seeds memorized the training set by step 100, but none reached 99% validation accuracy within 25,000 steps. Their final validation accuracies were 29.54%, 31.77%, and 51.97%; final test accuracies were 29.76%, 31.53%, and 55.27%. Seed 2 improved most and was still improving slowly, but remained far below the declared 99% threshold. Final validation losses were 8.46, 7.03, and 2.51, with total parameter L2 norms of 1,117.23, 1,017.55, and 1,031.18.

### 4.3 Confirmatory test set

The test set was opened once after formal training and reproduced the validation pattern. At the shared M checkpoint (step 100), test accuracy was 17.11–30.36% across all six runs. At the F checkpoint, all three weight-decay-1.0 runs reached 100% test accuracy (test loss \(1.12\times10^{-3}\), \(2.21\times10^{-4}\), \(3.19\times10^{-3}\)), whereas the zero-decay runs reached 29.76%, 31.53%, and 55.27% (test loss 8.37, 7.08, 2.25). No test number was used to select models, checkpoints, seeds, or stopping points.

### 4.4 Secondary observations: loss and parameter norm

![Training and validation loss curves](results/formal/724959df-306c99f3-f189d27b/analysis/figures/loss_curves.png)

*Figure 3. Training and validation cross-entropy (log scale) for all runs.*

![Total parameter L2 norm](results/formal/724959df-306c99f3-f189d27b/analysis/figures/weight_norm.png)

*Figure 4. Total trainable-parameter L2 norm. This is a diagnostic only; no internal mechanism is inferred.*

The zero-decay runs ended with training loss around \(4\times10^{-8}\)–\(6\times10^{-8}\), yet their validation losses were much larger (8.46, 7.03, 2.51) and their parameter norms grew to about 1,018–1,117. The decayed runs ended at training losses \(5.74\times10^{-5}\)–\(9.18\times10^{-4}\), validation losses \(2.52\times10^{-4}\)–\(3.81\times10^{-3}\), and norms 25.22–30.67. These numbers are consistent with the intended contrast between fitting the training set and generalizing, but this experiment does not identify the algorithmic or representational mechanism behind the difference.

### 4.5 Run-to-run variation

The qualitative outcome was stable across seeds, but timing and zero-decay final accuracy varied. Among decayed runs, `T_grok` ranged from 900 to 1,900 and delay from 800 to 1,800; among zero-decay runs, final validation accuracy ranged from 29.54% to 51.97%. Three seeds are sufficient here to show that the pattern is not tied to one initialization, but median and range are descriptive only and should not be treated as precise population estimates.

## 5. Discussion

### 5.1 Answer to the research question

Within this frozen setting, the answer is yes to delayed generalization with weight decay 1.0, and no to reaching the declared grokking criterion without it within budget. All six models memorized quickly. All three weight-decay-1.0 runs subsequently moved from 17–30% validation accuracy at memorization to 100% validation and test accuracy, with `T_grok` between 900 and 1,900 steps after starting from the same seed initialization as their zero-decay partners. None of the three zero-decay runs reached 99% validation accuracy in 25,000 steps. H1 and H2 are therefore supported.

The fact that validation accuracy at memorization was already 16.79–29.86% (test 17.11–30.36%), rather than near the 1.03% random baseline, matters. The zero-decay runs were not stuck at chance, and the decayed runs did not jump from pure guessing. The measured event is a later, large improvement in held-out accuracy after the training objective was essentially solved. This is why the report defines the event explicitly in terms of validation thresholds and reports the full curves.

### 5.2 What this does and does not establish

Only weight decay differed between the two comparison groups in each seed. The observed difference in transition outcome is therefore attributable to weight decay within this setup, subject to the usual finite-sample and hardware caveats. The result is not evidence that weight decay is universally necessary for grokking. The reference reports that weight decay 0.0 groks at 40% training data, so the zero-decay conclusion here is explicitly conditional on 30% training data, this model, this optimizer/learning-rate setting, and 25,000 steps.

The experiment is behavioral. It does not inspect Fourier structure, attention circuits, logits, or other internal representations. The weight-norm curves are reported as a secondary diagnostic and do not by themselves establish a mechanism. Likewise, "memorization" here means reaching near-perfect training accuracy; it is not a claim about a unique internal solution.

### 5.3 Practical reading

For this setting, checking only training loss or training accuracy would not reveal whether the model will generalize later. Validation-based checkpointing and reporting the full trajectory remain essential. The wide gap between the memorization checkpoint and final performance is also why the one-time test evaluation included both M and F checkpoints: it makes the delayed transition visible without allowing test feedback into training.

## 6. Validity boundaries and limitations

**Internal validity.** The design uses one fixed data split (`data_seed = 2025`), one training fraction, one modulus, one architecture, one optimizer and learning rate, and three training seeds per condition. The two decay conditions share the data split, and matched seeds share their initialization. Runs were executed from a single clean revision on one XPU device. Reproducing on different hardware may produce small numerical differences.

**Construct validity.** The primary events are threshold crossings on validation accuracy: 99.9% for `T_mem` and two consecutive evaluations at 99% for `T_grok`. These thresholds are conventions, and the 100-step evaluation grid quantizes event times. Because the training set is noiseless and exhaustive, accuracy is an appropriate behavioral measure, but it does not establish that a particular rule or circuit was learned.

**Statistical validity.** Each condition has only three seeds. The reported ranges and medians are descriptive; no hypothesis tests or confidence intervals are claimed. Seed variation was visible (`T_grok` 900–1,900; zero-decay final test accuracy 29.76–55.27%), which reinforces the need to report every seed. Evaluation uses 941 validation examples; its 99% threshold corresponds to a small number of errors, and per-target validation counts are as low as 3.

**External validity.** Results are specific to \(p = 97\), this one-layer Transformer, 30% training data, symmetric tokenization `[a, b, =]`, AdamW with the stated hyperparameters, two weight-decay values, and a 25,000-step budget. They cannot be generalized to other moduli, larger models, other data fractions, other regularization schemes, or long post-grokking training. In particular, weight decay 0.0 is not claimed to be unable to grok in general; prior third-party results show otherwise at 40% training data.

**Scope exclusions.** Anti-grokking, mechanism/interpretability analysis, architecture or optimizer comparisons, and hyperparameter searches were deliberate non-goals. The pilot and formal runs used validation only for monitoring and stopping; the test set was evaluated once, so its results are confirmatory for this batch and cannot be reused to select or adjust this experiment.

**Artifact boundary.** Model checkpoints are local and Git-ignored because of their binary size; committed metrics, manifests, and the test manifest contain the complete reported evidence and hashes. The `final-test` command is intentionally single-use for a batch. Reproducing from scratch requires a new batch and a fresh training run.

## 7. Conclusion

The primary research question is answered within the declared scope. On modular addition modulo 97, with the frozen one-layer Transformer and fixed data split, all six runs memorized the training set by step 100. With weight decay 1.0, all three seeds exhibited delayed generalization: validation and test accuracy rose from about 17–30% at memorization to 100% after 800–1,800 additional optimizer steps. With weight decay 0.0, no seed reached the pre-declared validation criterion within 25,000 steps; final test accuracy was at most 55.27%. These results support H1 and H2 and show that, in this small setting, weight decay had a large effect on whether and when generalization emerged after memorization. The result does not establish weight decay as a universal requirement for grokking.

## 8. Reproducibility: commands, environment, and artifacts

### 8.1 Environment

| Item | Value |
| --- | --- |
| Python | 3.14.11 |
| uv | 0.14.0 |
| PyTorch | 2.16.0+xpu |
| triton-xpu | 3.9.1 |
| Device | Intel(R) Arc(TM) Pro 140T GPU (32 GB) |
| Formal training revision | `724959df27d03df182fa8566bce96157c695acaa` |
| Final-test revision | `85e918d6b9b59f9246939425896c7deb7722875b` |

Dependencies are pinned in `uv.lock`. `torch` and `triton-xpu` come from the explicit PyTorch XPU index in `pyproject.toml`; CPU is a supported fallback, and CUDA is not required.

### 8.2 Commands

Run from the experiment directory:

```powershell
uv sync --frozen
uv run pytest
uv run python scripts/generate_data.py --check
uv run python scripts/analyze_data.py --check
uv run python main.py smoke --config configs/pilot.toml --device xpu --steps 2
uv run python main.py pilot --config configs/pilot.toml --device auto
uv run python main.py formal --config configs/formal.toml --device auto
uv run python main.py final-test --batch-dir results/formal/724959df-306c99f3-f189d27b
uv run python main.py analyze --batch-dir results/formal/724959df-306c99f3-f189d27b
```

The training commands are resumable: rerunning resumes unfinished runs from their latest checkpoint and skips completed ones. `formal` and `final-test` require a clean Git worktree. `final-test` refuses a second run for the same batch. Analysis can be regenerated from committed metrics without retraining.

### 8.3 Main committed artifacts

- [`data/`](data/): deterministic train/validation/test CSV snapshot, merged view, and `manifest.json` with SHA-256 hashes.
- [`analysis/data_profile.md`](analysis/data_profile.md): lightweight EDA report.
- [`results/pilot/328df8e7-306c99f3-6e8538f9/`](results/pilot/328df8e7-306c99f3-6e8538f9/): pilot metrics and manifest.
- [`results/formal/724959df-306c99f3-f189d27b/batch_manifest.json`](results/formal/724959df-306c99f3-f189d27b/batch_manifest.json): formal matrix, device, environment, revisions, and run summaries.
- [`results/formal/724959df-306c99f3-f189d27b/test_metrics.csv`](results/formal/724959df-306c99f3-f189d27b/test_metrics.csv): one-time test evaluation for all M/F checkpoints.
- [`results/formal/724959df-306c99f3-f189d27b/test_manifest.json`](results/formal/724959df-306c99f3-f189d27b/test_manifest.json): test data hash, checkpoint hashes, revisions, and environment.
- [`results/formal/724959df-306c99f3-f189d27b/analysis/summary.md`](results/formal/724959df-306c99f3-f189d27b/analysis/summary.md): formal summary tables and figure links.
- Per-run `metrics.csv` and `manifest.json` files under `results/formal/724959df-306c99f3-f189d27b/`.

The worktree was clean at formal training and at final testing. Implementation and pilot were committed as `724959d`, formal results as `85e918d`, and final test/analysis/documentation as `a355d9a`; the root README was updated to mark Experiment 002 completed in `0ece9be`.

## References

- Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177.
- Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress Measures for Grokking via Mechanistic Interpretability.* arXiv:2301.05217.
- Liu, Z., Michaud, E. J., & Tegmark, M. (2023). *Omnigrok: Grokking Beyond Algorithmic Data.* arXiv:2210.01117.
- [`porth-bot/grokking-transformer`](https://github.com/porth-bot/grokking-transformer): public third-party reproduction used as a configuration reference; accessed 2026-12-21.
