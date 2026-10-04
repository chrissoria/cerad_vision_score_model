# Pentagon Final Targeted Pilot Results

Date: 2026-08-05

## Run

- Training source: `pentagon/train_pool_excluding_holdout_expanded_v1.csv`
- Training rows: 322
- Holdout source: `pentagon/holdout_expanded_v1.csv`
- Holdout rows: 48
- Clean holdout rows: 47, excluding `1751029530638.jpg` because downstream labels remain unresolved
- Model: DINOv2-base, pentagon wrapper, no horizontal flip, 5 LP epochs + 3 LoRA epochs
- Run directory: `/private/tmp/cerad_pentagon_final_370_fastcache`
- Best linear-probe checkpoint: `/private/tmp/cerad_pentagon_final_370_fastcache/checkpoints/best_model_linear_probe.pt`
- Best LoRA checkpoint: `/private/tmp/cerad_pentagon_final_370_fastcache/checkpoints/best_model_lora_finetune.pt`

The final `final_model.pt` write failed after LoRA training because the local disk was nearly full. The partial file in that checkpoint directory should not be used. Metrics below use the intact best-epoch checkpoints.

## Added Training Examples In This Batch

- `center_not_four1.jpeg` through `center_not_four4.jpeg`: all other criteria pass, but the center is not a four-sided figure
- `no_overlap1.jpeg` through `no_overlap4.jpeg`: two five-sided shapes, but no true overlap
- `both_not5_1.jpeg` through `both_not5_3.jpeg`: overlap and center are acceptable, but both side-count heads should fail

## Internal Validation

Best linear-probe checkpoint:

- Average validation accuracy: 75.46%
- `drawing_present`: 95.38%
- `two_shapes`: 87.50%
- `overlapping`: 75.93%
- `center_four`: 71.74%
- `5_sides_left`: 61.11%
- `5_sides_right`: 61.11%

Best LoRA checkpoint:

- Average validation accuracy: 79.89%
- `drawing_present`: 96.92%
- `two_shapes`: 92.19%
- `overlapping`: 83.33%
- `center_four`: 71.74%
- `5_sides_left`: 62.96%
- `5_sides_right`: 72.22%

## Expanded Holdout Metrics

Clean 47-row holdout, excluding unresolved downstream row:

| Checkpoint / rule | Accuracy | Balanced Accuracy | Sensitivity | Specificity | TP | TN | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LP, default argmax | 53.2% | 54.5% | 66.7% | 42.3% | 14 | 11 | 15 | 7 |
| LP, threshold 0.70 | 61.7% | 59.9% | 42.9% | 76.9% | 9 | 20 | 6 | 12 |
| LP, threshold 0.75 | 63.8% | 61.4% | 38.1% | 84.6% | 8 | 22 | 4 | 13 |
| LoRA, default argmax | 55.3% | 54.1% | 42.9% | 65.4% | 9 | 17 | 9 | 12 |
| LoRA, threshold 0.60 | 63.8% | 60.9% | 33.3% | 88.5% | 7 | 23 | 3 | 14 |
| LoRA, threshold 0.70 | 61.7% | 57.6% | 19.0% | 96.2% | 4 | 25 | 1 | 17 |

## Component Metrics

Clean 47-row expanded holdout:

| Checkpoint | Dimension | N | Accuracy |
| --- | --- | ---: | ---: |
| LP | `drawing_present` | 47 | 93.6% |
| LP | `two_shapes` | 44 | 90.9% |
| LP | `overlapping` | 40 | 85.0% |
| LP | `center_four` | 36 | 86.1% |
| LP | `5_sides_left` | 40 | 75.0% |
| LP | `5_sides_right` | 40 | 60.0% |
| LoRA | `drawing_present` | 47 | 93.6% |
| LoRA | `two_shapes` | 44 | 90.9% |
| LoRA | `overlapping` | 40 | 90.0% |
| LoRA | `center_four` | 36 | 86.1% |
| LoRA | `5_sides_left` | 40 | 70.0% |
| LoRA | `5_sides_right` | 40 | 55.0% |

## Interpretation

The final targeted 370-row retrain did not improve the fixed expanded holdout. The added examples should remain in the labeled pool, but this single retrain appears to have destabilized the side-count heads, especially `5_sides_right`.

The previous 359-row augmented checkpoint remains the best pilot checkpoint against the corrected holdout labels. Use `pentagon/pilot_test_augmented_359_results.md` as the current benchmark and treat this final run as a negative robustness check rather than a replacement model.

## Artifacts

- `/private/tmp/cerad_pentagon_final_370_fastcache/holdout_predictions_joined_best_lp.csv`
- `/private/tmp/cerad_pentagon_final_370_fastcache/holdout_metrics_summary_best_lp.csv`
- `/private/tmp/cerad_pentagon_final_370_fastcache/holdout_component_metrics_best_lp.csv`
- `/private/tmp/cerad_pentagon_final_370_fastcache/holdout_error_review_best_lp.csv`
- `/private/tmp/cerad_pentagon_final_370_fastcache/holdout_predictions_joined_best_lora.csv`
- `/private/tmp/cerad_pentagon_final_370_fastcache/holdout_metrics_summary_best_lora.csv`
- `/private/tmp/cerad_pentagon_final_370_fastcache/holdout_component_metrics_best_lora.csv`
- `/private/tmp/cerad_pentagon_final_370_fastcache/holdout_error_review_best_lora.csv`
