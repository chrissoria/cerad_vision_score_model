# Pentagon Oversampling Pilot Results

Date: 2026-09-29

## Question

Can oversampling the two rare classes, with no new data collection, repair the
two heads that behaved as constant predictors in `best_pilot_augmented_1932.pt`
(`center_four` 0/5 negatives, `drawing_present` 0/3 negatives)?

## Setup

Same engine, hyperparameters, and row-level split as the active checkpoint
(5 LP + 3 LoRA epochs, batch 8, seed 42, six orientation variants per drawing).
Differences:

| | `best_pilot_augmented_1932` | `oversample_2580` |
| --- | ---: | ---: |
| Distinct drawings | 322 | 336 |
| Training rows | 1932 | 2580 |
| `no_drawing` repeats | 1x | 3x (20.2% of rows) |
| `not_center_four` repeats | 1x | 2x (26.7% of `center_four`-labeled rows) |

The 336 drawings are the 351 rows of `pentagon/train_data.csv` minus 15 whose
source images are no longer on Drive: `no_drawing_pentagon1-8.jpeg` and
`right_side_5_left_no{2,4,6,7,8,9,10}.jpeg`. They include the 29 rows added
since the active checkpoint (18 no-drawing pages, 11 reference-only pages). The
comparison therefore changes data and oversampling together.

Build and train:

```bash
python build_pentagon_augmented_csv.py --labels_csv ./pentagon/train_data.csv \
    --image_out_dir ./pentagon/augmented_images \
    --output_csv ./pentagon/train_augmented_oversampled.csv \
    --oversample drawing_present=no_drawing:3 center_four=not_center_four:2 \
    --skip_missing
python dinov2_pentagon_classifier.py --mode train --image_dir . \
    --labels_csv ./pentagon/train_augmented_oversampled.csv \
    --save_dir ./pentagon/checkpoints/oversample_2580 \
    --batch_size 8 --lp_epochs 5 --ft_epochs 3 --seed 42
```

Both checkpoints were evaluated in the same environment (`AI` conda env; the
base env's numpy 2.4.6 no longer imports `peft`). The baseline re-evaluation
reproduced its documented numbers (AUC 0.901, 78.7% at `min` 0.70).

## Per-Head Results (clean 47-row holdout, argmax)

| Head | Neg. recall before | Neg. recall after | Head AUC before | Head AUC after | Gain over majority after |
| --- | ---: | ---: | ---: | ---: | ---: |
| `center_four` | 0/5 | **3/5** | 0.787 | **0.942** | -2.8 |
| `drawing_present` | 0/3 | **1/3** | 1.000 | 0.674 | +2.1 |
| `overlapping` | 3/4 | 3/4 | 0.819 | 0.979 | +5.0 |
| `two_shapes` | 1/4 | 1/4 | 0.925 | 0.938 | 0.0 |
| `5_sides_left` | 5/9 | 6/9 | 0.921 | 0.914 | +7.5 |
| `5_sides_right` | 5/10 | 5/10 | 0.883 | 0.880 | +10.0 |

`center_four` is no longer constant. Its argmax accuracy is unchanged (83.3%)
because it now trades: 3 of 5 negatives right, 4 of 31 positives wrong, where
before it was 0 and 0. Head AUC shows the discrimination is real. The two
negatives it still misses score 0.58 and 0.60, so under the `min` 0.70 rule all
five negatives fail the drawing.

`drawing_present` moved the two printed-stimulus-only pages from P(drawing)
0.78/0.79 to 0.44/0.55. The head AUC drop is entirely the third no-drawing row,
`1698342825872.jpg`, the photo with no page in frame, which rose from 0.84 to
0.96 (Task 4 in `PENTAGON_NEXT_TASKS.md`; not reachable by more blank pages).
Task 1's acceptance bar, `1720104339100.jpg` below 0.5, is not met (0.552).

## Final-Score Results (clean 47-row holdout)

| Rule | Before acc / bal / sens / spec | After acc / bal / sens / spec |
| --- | --- | --- |
| AUC, `min` combiner | 0.901 | 0.918 |
| `min` 0.50 (argmax) | 70.2 / 73.1 / 100.0 / 46.2 | 80.9 / 81.8 / 90.5 / 73.1 |
| `min` 0.70 | 78.7 / 78.5 / 76.2 / 80.8 | **83.0 / 81.9 / 71.4 / 92.3** |

Paired bootstrap on the `min` AUC: +0.016, 95% CI [-0.078, +0.110],
P(better) = 0.64. The ranking gain is not distinguishable from zero. The
improvement is in where the errors fall: false passes drop from 5 to 2, false
fails rise from 5 to 6, and argmax no longer over-passes.

Errors at `min` 0.70: 2 false positives (`1720104339100.jpg`, a printed-only
page at P(drawing) 0.552; `1685280022367.jpg`) and 6 false negatives, four of
them failing on a side-count head between 0.40 and 0.61.

## Caveats

- This holdout has now judged nine model variants; the 0.70 accuracy figures are
  selection-tuned. With 5 `not_center_four` and 3 `no_drawing` rows, the rare-class
  results rest on a handful of drawings (Task 6 probe sets are still needed).
- Data and oversampling changed together; the 15 missing source images mean
  this is not a strict superset of the baseline's training data.
- Row-level split, as in the baseline: validation accuracy (92.4% average) is
  inflated by variant leakage; the holdout is unaffected.

## Follow-Up Run: `oversample_2796` (2026-10-03)

Same recipe and hyperparameters, with 15 new staged images added to the pool:
8 reference-only pages in varied settings (`reference_no_drawing7`, `13`-`19`),
5 non-four-sided crossings (`center_not_four5`-`9`), one two-squares page
(`both_not5_4`), and one small-but-four-sided pass (`small_center_four_perfect1`).
351 drawings with images on disk -> 2796 rows; `no_drawing` 23.8% of rows,
`not_center_four` 29.1% of `center_four`-labeled rows. The same 15 source images
are still missing and skipped.

| Clean 47-row holdout | `augmented_1932` | `oversample_2580` | `oversample_2796` |
| --- | ---: | ---: | ---: |
| AUC, `min` combiner | 0.901 | 0.918 | 0.914 |
| Accuracy at `min` 0.70 | 78.7% | 83.0% | **85.1%** |
| Sensitivity / specificity at 0.70 | 76.2 / 80.8 | 71.4 / 92.3 | 76.2 / 92.3 |
| False passes / false fails at 0.70 | 5 / 5 | 2 / 6 | 2 / 5 |
| `drawing_present` neg. recall, gain | 0/3, 0.0 | 1/3, +2.1 | **2/3, +4.3** |
| `center_four` neg. recall, gain | 0/5, -2.8 | 3/5, -2.8 | **3/5, +2.8** |
| `center_four` head AUC | 0.787 | 0.942 | 0.826 |
| `5_sides_left` / `5_sides_right` accuracy | 85.0 / 82.5 | 85.0 / 85.0 | 85.0 / 90.0 |
| `two_shapes` neg. recall, gain | 1/4, +2.3 | 1/4, 0.0 | 1/4, 0.0 |

Both acceptance bars in `PENTAGON_NEXT_TASKS.md` are now met on the holdout:
Task 1 (`1720104339100.jpg` at P(drawing) 0.390, below 0.5; negative recall 2/3;
all 44 `drawing` rows correct) and Task 3 (`center_four` gain positive, negative
recall above 0). The remaining `drawing_present` miss is the out-of-frame photo
`1698342825872.jpg` (0.747), which is Task 4.

The two oversampled runs are not distinguishable from each other on ranking
(paired bootstrap on `min` AUC, 2796 minus 2580: -0.004, 95% CI [-0.071, +0.068]),
and `center_four` head AUC moved down between them while its accuracy moved up;
with 5 negatives both movements are within noise. One bad crossing,
`1685194135814.jpg`, scores 0.87 and is one of the two remaining false passes.
`two_shapes` is now the weakest head by gain over majority.

## What Followed (2026-10-03 to 2026-10-04)

Cross-validation showed that the holdout's `center_four` reading above was within
noise, and a first fresh batch of 50 participant drawings showed the head scoring
good crossings too low after its negatives were oversampled. Scoring now undoes
that shift (`score_calibration`) and the default threshold moved to `0.60`. The
locked model was `pentagon_score_v1_3384.pt` then `pentagon_score_v2_3804.pt`, and is now `pentagon_score_v3_4134.pt`; see `pentagon/cross_validation_results.md`
for the cross-validation and blind-test results that supersede the holdout figures here.
