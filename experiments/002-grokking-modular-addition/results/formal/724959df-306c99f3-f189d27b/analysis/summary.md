# Formal batch summary

Batch: `724959df-306c99f3-f189d27b` — device `xpu`; Git revision `724959df27d03df182fa8566bce96157c695acaa`.

All numbers below come from committed per-step metrics and the one-time
`test_metrics.csv`. Report every seed; median/range summaries at n = 3 are
descriptive only and are not significance tests.

## Per-run summary

| run_id | weight_decay | train_seed | steps_completed | memorize_step | grok_step | grok_censored | delay_steps | val_accuracy_at_memorize | best_validation_accuracy | best_validation_step | final_train_loss | final_train_accuracy | final_validation_loss | final_validation_accuracy | final_weight_norm | memorize_test_accuracy | final_test_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wd0_seed0 | 0 | 0 | 25000 | 100 | — | True | — | 0.1679 | 0.2986 | 24600 | 5.532e-08 | 1 | 8.464 | 0.2954 | 1117 | 0.1711 | 0.2976 |
| wd0_seed1 | 0 | 1 | 25000 | 100 | — | True | — | 0.2678 | 0.3199 | 22100 | 4.371e-08 | 1 | 7.033 | 0.3177 | 1018 | 0.274 | 0.3153 |
| wd0_seed2 | 0 | 2 | 25000 | 100 | — | True | — | 0.2965 | 0.5197 | 25000 | 5.903e-08 | 1 | 2.51 | 0.5197 | 1031 | 0.302 | 0.5527 |
| wd1_seed0 | 1 | 0 | 2400 | 100 | 1900 | False | 1800 | 0.1722 | 1 | 2000 | 0.0004772 | 1 | 0.001168 | 1 | 28.49 | 0.1748 | 1 |
| wd1_seed1 | 1 | 1 | 2200 | 100 | 1600 | False | 1500 | 0.2689 | 1 | 1800 | 5.745e-05 | 1 | 0.0002523 | 1 | 30.67 | 0.279 | 1 |
| wd1_seed2 | 1 | 2 | 1500 | 100 | 900 | False | 800 | 0.2986 | 1 | 1100 | 0.0009182 | 1 | 0.003809 | 1 | 25.22 | 0.3036 | 1 |

`memorize_step` is T_mem (first train accuracy >= 0.999); `grok_step` is T_grok
(first of two consecutive validation evaluations >= 0.99). A missing `grok_step`
with `grok_censored=True` means the threshold was not reached within the budget.

## Per-condition summary

| weight_decay | n_runs | n_memorized | n_grokked | n_censored | memorize_step_median | memorize_step_min | memorize_step_max | grok_step_median | grok_step_min | grok_step_max | delay_steps_median | delay_steps_min | delay_steps_max | val_accuracy_at_memorize_median | val_accuracy_at_memorize_min | val_accuracy_at_memorize_max | final_validation_accuracy_median | final_validation_accuracy_min | final_validation_accuracy_max | final_test_accuracy_median | final_test_accuracy_min | final_test_accuracy_max | memorize_test_accuracy_median | memorize_test_accuracy_min | memorize_test_accuracy_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 3 | 3 | 0 | 3 | 100 | 100 | 100 | — | — | — | — | — | — | 0.2678 | 0.1679 | 0.2965 | 0.3177 | 0.2954 | 0.5197 | 0.3153 | 0.2976 | 0.5527 | 0.274 | 0.1711 | 0.302 |
| 1 | 3 | 3 | 3 | 0 | 100 | 100 | 100 | 1600 | 900 | 1900 | 1500 | 800 | 1800 | 0.2689 | 0.1722 | 0.2986 | 1 | 1 | 1 | 1 | 1 | 1 | 0.279 | 0.1748 | 0.3036 |

For `n_grokked < n_runs`, the grok/delay median/min/max use observed values only;
`n_censored` counts runs that never reached the validation grok criterion.

## Figures

![Accuracy curves](figures/accuracy_curves.png)

![Loss curves](figures/loss_curves.png)

![Weight norm](figures/weight_norm.png)

![Event timeline](figures/event_timeline.png)
