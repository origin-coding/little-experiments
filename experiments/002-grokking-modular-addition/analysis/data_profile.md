# Dataset profile — Modular Addition (p = 97)

Generated from the CSV files in `data/` by `scripts/analyze_data.py`. This is a
descriptive, reproducible data profile; it does not change the split or tune any
model setting. Regenerate with `uv run python scripts/analyze_data.py`; verify
freshness with `uv run python scripts/analyze_data.py --check`.

## Dataset and split

The task is the finite residue table `c = (a + b) mod 97`: all 9,409 ordered pairs
`(a, b)` in `{0, ..., 96}^2` appear once. `id = a * 97 + b`; the three split files
share the same field layout (`id, a, b, target`) and the merged file adds `split`.

| Split | Rows | Share | Unique ids | Duplicate rows | Missing values |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 9,409 | 100.00% | 9,409 | 0 | 0 |
| Train | 2,823 | 30.00% | 2,823 | 0 | 0 |
| Validation | 941 | 10.00% | 941 | 0 | 0 |
| Test | 5,645 | 60.00% | 5,645 | 0 | 0 |

## Target-class distribution

| Split | Min count | Max count | Mean | Std (ddof=0) | Max / min | Majority-class baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 19 | 40 | 29.10 | 4.40 | 2.11 | 1.42% |
| Validation | 3 | 19 | 9.70 | 3.25 | 6.33 | 2.02% |
| Test | 40 | 70 | 58.20 | 5.02 | 1.75 | 1.24% |
| All | 97 | 97 | 97.00 | 0.00 | 1.00 | 1.03% |

Random guessing is 1/97 = 1.03% for every split.
The full 9,409-row universe is exactly balanced: every target class occurs 97 times.
The random split introduces finite-sample variation:

- **Train:** 19–40 examples per target (least frequent: `69` at 19; most frequent: `95` at 40).
- **Validation:** 3–19 examples per target (least frequent: `65` at 3; most frequent: `34` at 19).
- **Test:** 40–70 examples per target (least frequent: `34` at 40; most frequent: `49` at 70).

![Target-class counts by split](figures/target_distribution.png)

The validation set is the smallest split and has visibly uneven per-class denominators.
The primary metric is overall accuracy over all pairs in a split; per-class validation
accuracy would be very noisy and is not part of the experiment.

## Operand coverage

| Split | Distinct a | a count min–max | Distinct b | b count min–max |
| --- | ---: | ---: | ---: | ---: |
| Train | 97 | 20–40 | 97 | 19–39 |
| Validation | 97 | 4–17 | 97 | 2–18 |
| Test | 97 | 49–70 | 97 | 47–71 |
| All | 97 | 97–97 | 97 | 97–97 |

## Commutativity: reversed pairs in training

Modular addition is commutative, so `(a, b)` and `(b, a)` always share a target.
The table counts diagonal examples (`a = b`) and, among off-diagonal examples, how
many have their reversed pair `(b, a)` present in the training split. This is not
train/test overlap; it describes how often the symmetry partner is available as data.

| Split | Diagonal (a = b) | Off-diagonal examples | Off-diagonal with reverse in train | Fraction |
| --- | ---: | ---: | ---: | ---: |
| Train | 31 | 2,792 | 852 | 30.52% |
| Validation | 13 | 928 | 275 | 29.63% |
| Test | 53 | 5,592 | 1,665 | 29.77% |
| All | 97 | 9,312 | 2,792 | 29.98% |

In the training split alone, 426 of 4,656 unordered off-diagonal pairs have both orientations present.

## Integrity checks

| Check | Result |
| --- | --- |
| `rows_total_9409` | pass |
| `split_sizes_match_protocol` | pass |
| `ids_unique_and_contiguous` | pass |
| `ids_match_a_p_plus_b` | pass |
| `pairs_unique_and_exhaustive` | pass |
| `targets_match_formula` | pass |
| `splits_pairwise_disjoint` | pass |
| `all_targets_present_in_each_split` | pass |

These checks and the byte-level `generate_data.py --check` verify structural
correctness of the dataset. The distribution tables above describe the consequences
of the fixed random split rather than a defect.
