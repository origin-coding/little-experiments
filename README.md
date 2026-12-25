# little-experiments

A collection of small, self-contained research experiments.

This repository contains personal experiments exploring machine learning, deep learning, statistics, algorithms, and other technical topics.

The goal is not necessarily to produce novel research. Instead, each experiment starts from a focused question, uses a small and reproducible experimental setup, analyzes the observed results, and reaches a clear conclusion.

## Principles

- Keep experiments small and focused.
- Prefer reproducibility over infrastructure.
- Change as few variables as necessary.
- Treat negative and unexpected results as valid outcomes.
- Avoid turning experiments into reusable frameworks.
- Keep individual experiments independently reproducible.
- Finish experiments instead of continuously expanding their scope.

## Experiments

| ID | Experiment | Topic | Status |
| --- | --- | --- | --- |
| 001 | [Label Noise Memorization](experiments/001-label-noise-memorization/) | Memorization dynamics under synthetic label noise | Completed |
| 002 | [Grokking on Modular Addition](experiments/002-grokking-modular-addition/) | Delayed generalization on modular addition | Protocol draft |

## Structure

```text
little-experiments/
├── experiments/
│   ├── 001-label-noise-memorization/
│   ├── 002-...
│   └── ...
├── AGENTS.md
├── LICENSE
└── README.md
```

Each directory under `experiments/` is an independent project.

Python experiments generally maintain their own:

```text
pyproject.toml
uv.lock
.python-version
```

There is intentionally no shared Python environment at the repository root.

## Reproduction

Reproduction instructions belong to each experiment's README.

Experiments may use different Python versions, dependency versions, datasets, or tools depending on their requirements.

Large datasets and model artifacts are not stored directly in this repository unless an experiment has a specific reason to include them.

Small result files and final figures may be committed so that conclusions can be inspected without rerunning every experiment.

## License

Unless otherwise stated within an individual experiment, the source code in this repository is available under the MIT License.
