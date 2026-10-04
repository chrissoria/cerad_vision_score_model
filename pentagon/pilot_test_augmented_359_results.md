# Pentagon Augmented Pilot Test Results

Date: 2026-08-05

## Run

- Training source: `pentagon/train_pool_excluding_holdout_expanded_v1.csv`
- Training rows: 311
- Holdout source: `pentagon/holdout_expanded_v1.csv`
- Holdout rows: 48
- Clean holdout rows: 47, excluding `1751029530638.jpg` because downstream labels remain unresolved
- Model: DINOv2-base, pentagon wrapper, no horizontal flip, 5 LP epochs + 3 LoRA epochs
- Source checkpoint: `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/checkpoints/final_model.pt`
- Pinned active checkpoint: `pentagon/checkpoints/best_pilot_359_threshold070.pt`

## Added Training Examples In This Batch

- `odd_shape_perfect1.jpeg` through `odd_shape_perfect4.jpeg`: all-pass unusual-orientation examples
- `left_side_odd_right4_1.jpeg` through `left_side_odd_right4_4.jpeg`: right-side four-sided failures
- `far_but_perfect_pent1.jpeg` through `far_but_perfect_pent4.jpeg`: all-pass far-away/framed examples
- `far_right_side_4.jpeg`: far-away right-side four-sided failure
- `far_but_perfect_synthetic1.png` through `far_but_perfect_synthetic4.png`: synthetic all-pass far-away/framed examples

## Internal Validation

- Best linear-probe average validation accuracy: 79.44%
- Best LoRA average validation accuracy: 82.27%
- Best LoRA component validation accuracy:
  - `drawing_present`: 96.83%
  - `two_shapes`: 95.16%
  - `overlapping`: 84.91%
  - `center_four`: 69.57%
  - `5_sides_left`: 75.47%
  - `5_sides_right`: 71.70%

## Expanded Holdout Metrics

Clean 47-row holdout, excluding unresolved downstream row:

| Rule | Accuracy | Balanced Accuracy | Sensitivity | Specificity | TP | TN | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default argmax | 66.0% | 67.9% | 85.7% | 50.0% | 18 | 13 | 13 | 3 |
| Threshold 0.60 | 74.5% | 75.5% | 85.7% | 65.4% | 18 | 17 | 9 | 3 |
| Threshold 0.65 | 74.5% | 75.5% | 85.7% | 65.4% | 18 | 17 | 9 | 3 |
| Threshold 0.70 | 76.6% | 76.1% | 71.4% | 80.8% | 15 | 21 | 5 | 6 |

## Fixed-18 Subset Metrics

Current fixed-18 labels include one unresolved downstream row. The clean fixed subset has 17 rows.

| Rule | Accuracy | Balanced Accuracy | Sensitivity | Specificity | TP | TN | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default argmax, fixed 17 clean | 64.7% | 67.9% | 85.7% | 50.0% | 6 | 5 | 5 | 1 |
| Threshold 0.70, fixed 17 clean | 88.2% | 87.9% | 85.7% | 90.0% | 6 | 9 | 1 | 1 |

## Component Metrics

Clean 47-row expanded holdout:

| Dimension | N | Accuracy |
| --- | ---: | ---: |
| `drawing_present` | 47 | 93.6% |
| `two_shapes` | 44 | 90.9% |
| `overlapping` | 40 | 87.5% |
| `center_four` | 36 | 86.1% |
| `5_sides_left` | 40 | 75.0% |
| `5_sides_right` | 40 | 75.0% |

## Interpretation

The new examples improved the internal validation signal and the fixed-18 thresholded result, but the expanded holdout shows the model is still over-passing under the default argmax rule. A stricter component-probability threshold remains important.

The metrics above use the corrected August 5, 2026 holdout labels after visual review. The earlier pre-correction expanded-holdout estimate was 72.3% accuracy and 71.7% balanced accuracy at threshold `0.70`.

For the current pilot, `0.70` is the better conservative operating point if false positives are more costly. `0.60` or `0.65` is preferable only if preserving sensitivity is the priority.

Remaining bottlenecks are `center_four` and side-count decisions, especially false positives where a non-five-sided shape looks pentagon-like.

## Artifacts

- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/prepare_summary.json`
- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/holdout_predictions_joined.csv`
- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/holdout_metrics_summary.csv`
- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/holdout_component_metrics.csv`
- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/holdout_error_review.csv`
- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/holdout_predictions_joined_current_labels.csv`
- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/holdout_metrics_summary_current_labels.csv`
- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/holdout_component_metrics_current_labels.csv`
- `/private/tmp/cerad_pentagon_pilot_augmented_359_fastcache/holdout_error_review_current_labels.csv`
