# PentagonScore

Starter multi-label classifier for an overlapping pentagons copy task. This scaffold follows the same DINOv2 ViT-B/14 plus multi-head classifier pattern as CircleScore and CubeScore.

## Status

This is a work-in-progress scoring model, not a production checkpoint. The current assumption is a copy task involving two overlapping pentagons. Before training a production model, confirm the exact source instrument, form, scoring rubric, and redistribution limits.

As of October 4, 2026, the modeling pool has `494` labeled rows under the dependency-masked scoring rules below: `446` training-pool rows and a fixed `48`-row expanded holdout. `15` training rows point at source images that are no longer on Drive (`no_drawing_pentagon1-8.jpeg`, `right_side_5_left_no{2,4,6,7,8,9,10}.jpeg`) and are skipped when the training set is built, leaving `431` trainable drawings. The clean headline holdout excludes `1751029530638.jpg`, a single unresolved downstream-scoring row, leaving `47` evaluable holdout rows.

The active checkpoint is `pentagon/checkpoints/pentagon_score_v1_3384.pt`, trained on October 4, 2026 on all 431 trainable drawings. A drawing passes when all six heads, the `drawing_present` gate included, score at least `0.70` (the `min` rule), after a correction to the `center_four` score that is saved in the checkpoint (`score_calibration`). The numbers to quote for it are the cross-validation and blind-test results in `pentagon/cross_validation_results.md`: cross-validated accuracy **84.8%** at that rule (95% CI 81-88%; sensitivity 80.9%, specificity 87.3%; AUC 0.921) over 401 drawings, and **80.0%** (24 of 30, 95% CI 63-90%) on a fresh random sample labeled without seeing model output. It is a first-pass scorer. At `0.70` its false passes and false fails are about equal in number (31 and 30 of 401), so the pass rate it reports is close to the true one; individual drawings whose only flaw is a shape that is not five-sided are still passed about a third of the time.

The recipe keeps the EXIF-uprighted images and six orientation variants introduced in August and adds three things: the rare classes are oversampled (`no_drawing` rows repeated 3x, `not_center_four` rows 2x); side-count labels are kept on the quarter-turn variants when both shapes carry the same label; and the pool grew by 29 blank-page rows, 15 staged images, and 80 randomly drawn participant photos labeled in October. Earlier checkpoints (`best_pilot_final_3180`, `best_pilot_oversample_2796`, `best_pilot_augmented_1932`, `best_pilot_359_threshold070`) remain available for reproducing earlier results; `best_pilot_final_3180` is the exact model behind the blind-test figure. See `pentagon/pilot_test_oversample_results.md`.

The oversampling targeted the two heads that behaved as constant predictors in `best_pilot_augmented_1932`: `drawing_present` (0 of 3 holdout blank pages caught) and `center_four` (0 of 5 non-four-sided crossings caught). Both failed toward a pass.

The earlier change that mattered was an image-loading bug rather than anything about the model. `284` of `370` corpus images carry EXIF `Orientation=6` ("rotate 90 degrees CW to display"), and PIL does not apply EXIF. Every model before August 6 therefore trained on pages rotated 90 degrees while labellers, using ordinary image viewers, saw them upright. The four orientation-invariant heads were unharmed; the two orientation-dependent side-count heads were the two worst heads in every earlier pilot. See `pentagon/pilot_test_orientation_results.md`.

| Metric on the clean 47-row holdout | `best_pilot_359_threshold070` | `best_pilot_augmented_1932` | `best_pilot_oversample_2796` | `pentagon_score_v1_3384` |
| --- | ---: | ---: | ---: | ---: |
| AUC, min combiner (threshold-free) | 0.775 | 0.899 | 0.914 | **0.967** |
| Accuracy at `min` 0.70 | 76.6% | 78.7% | 85.1% | **93.6%** |
| Accuracy at `min` 0.60 | - | 74.5% | - | 80.9% |
| Sensitivity / specificity at `min` 0.70 | 71.4% / 80.8% | 76.2% / 80.8% | 76.2% / 92.3% | 90.5% / 96.2% |
| `5_sides_left` | 75.0% | 85.0% | 85.0% | 87.5% |
| `5_sides_right` | 75.0% | 82.5% | 90.0% | 90.0% |
| `drawing_present` negative recall | 0/3 | 0/3 | 2/3 | 2/3 |
| `center_four` negative recall | 0/5 | 0/5 | 3/5 | 5/5 |

The last column is scored with `score_calibration` and with the gate at `0.70` (its AUC includes the gate); the others use the plain most-likely answer for the gate and no calibration. The holdout was used here only to check that the final retrain had not regressed.

Grouped 5-fold cross-validation (`pentagon/cross_validation_results.md`) is the estimate to quote, not the holdout. For the final recipe over 401 drawings at the operating rule (`min` 0.70, gate included): accuracy **84.8%** (95% CI 81-88%), sensitivity 80.9%, specificity 87.3%, AUC 0.921; on the 334 participant photos, 85.0%. At `0.60` it is 84.0% with sensitivity 91.7% and specificity 79.1%. With the threshold instead tuned on the other folds for balanced accuracy the estimate is 83.0% (95% CI 79.3-86.5%). Every head beats its majority baseline. `drawing_present` (99.0%; 36 of 37 blank pages fail the 0.70 gate) and `two_shapes` (96.7%) are solid; `center_four` is 83.7% against an 80.6% baseline; drawings whose only flaw is a shape that is not five-sided are caught 69% of the time and are the largest source of false passes. Pages photographed sideways or upside down score a few points lower than upright ones.

Treat the holdout figures in the table above as selection-tuned, not as a validation estimate. This 47-row holdout has judged more than a dozen model variants; at `n=47` one row is 2.1 points. The rare-class holdout results rest on 3 `no_drawing` and 5 `not_center_four` rows.

See [PentagonScore Robustness Check Plan](./ROBUSTNESS_CHECK_PLAN.md) for the model, parameter, validation, and benchmarking checks to complete before production use.

## Scoring Rule

The score is the study's item 32, "Dibujo de pentágonos (0-1)" (`cs_32`). From the scoring
form (`Cognitive Scoring 2023-05-22 espanol.docx`) and the cognitive assessment manual:

> Un punto si el sujeto dibuja: (a) dos pentágonos (figuras con 5 lados) superpuestos, Y
> (b) el punto de cruce crea una figura de 4 lados.

One point if the participant draws (a) two pentagons (five-sided figures) that overlap, and
(b) the crossing creates a four-sided figure. There is no partial credit.

The model reports the two criteria and the score:

| Output column | Values | Met when |
| --- | --- | --- |
| `criterion_a_pred` | 0/1 | there are two shapes, they overlap, and both have five sides |
| `criterion_b_pred` | 0/1 | the shapes overlap and the crossing region is four-sided |
| `final_score_pred` | 0/1 | `1` only when (a) and (b) are both `1` |

The two criteria are assembled from five finer checks, each a model head with its own 0/1
column, kept so a failed drawing shows which check failed:

| Check column | Feeds | Earned when |
| --- | --- | --- |
| `two_shapes_point` | (a) | a drawing is present and it has two shapes |
| `overlapping_point` | (a), (b) | the two shapes overlap |
| `5_sides_left_point` | (a) | the left shape has five sides |
| `5_sides_right_point` | (a) | the right shape has five sides |
| `center_four_point` | (b) | the crossing region is four-sided |

A check is earned when the model's confidence in it is at least the threshold (`0.70` by
default) and the checks it depends on were earned: nothing without a drawing, nothing else
without two shapes, no crossing without an overlap. Each row also carries the per-head
probabilities and `pass_probability`, for ranking a review queue.

In cross-validation (401 drawings), criterion (a) agrees with the labels on 85.3% of
drawings, criterion (b) on 84.8%, and the score on 84.8%.

Two parts of the study's procedure are outside what the model does:

- **Second attempts.** The manual allows a participant to redraw and says the best drawing
  is the one scored. The labels here treat more than two substantial shapes as
  `not_two_shapes`, so a page with a failed first attempt and a good second one is scored
  `0`. Not yet reconciled.
- **Not attempted.** "Could not (physical limitation)" and "refused" are codes 666 and 777
  on the form, taken from the interviewer's answer to item 32 (`c_32`), not from the page.
  Score only drawings that were attempted.

For `5_sides_left` and `5_sides_right`, use the center point of each shape: the shape with the smaller horizontal image coordinate is "left." If one shape is mostly above the other, still assign left/right by horizontal center.

## Reference Stimulus

Do not commit an official test reference image unless the project has permission to redistribute it. For documentation, use a permissioned schematic or a locally generated non-official example, and keep the exact source form in a controlled/private location for labelers. If a reference image is added later, place it under `pentagon/examples/` and state its source/license here.

## Label Schema

Use `pentagon/pentagon_labels_with_dropdowns.xlsx` for annotation, then export or copy labels into `pentagon/train_data.csv` and `pentagon/test_data.csv` with these columns:

```csv
image,filename,drawing_present,two_shapes,overlapping,center_four,5_sides_left,5_sides_right
```

| Dimension | Categories | Labeling question |
| --- | --- | --- |
| `image` | path | Absolute or relative path to the image. |
| `filename` | text | File basename for annotation convenience; ignored by training. |
| `drawing_present` | `drawing`, `no_drawing` | Is there any participant drawing? |
| `two_shapes` | `two_shapes`, `not_two_shapes` | Are two recognizable shapes present? |
| `overlapping` | `overlapping`, `not_overlapping` | Do the two shapes overlap? |
| `center_four` | `center_four`, `not_center_four` | Does the overlap/crossing region create a four-sided figure? |
| `5_sides_left` | `five_sides`, `not_five_sides` | Does the left shape have five sides? |
| `5_sides_right` | `five_sides`, `not_five_sides` | Does the right shape have five sides? |

## Dependency And Blank-Label Rules

Blank labels in downstream heads mean "not applicable" and are ignored by the training loss and per-head accuracy. They should not be treated as negative labels.

- `drawing_present` is required for every labeled row.
- `drawing_present` asks whether the **participant** drew anything. The printed stimulus figure appears on every form, so a page showing only the stimulus -- with no participant marks -- is `no_drawing`. A page carrying a participant drawing from a different CERAD item (a circle, cube, diamond, or clock) is `drawing_present=drawing` with `two_shapes=not_two_shapes`.
- Both labelings collapse to a final score of `0`, so this choice does not change scoring. It only decides which head learns the example.
- `drawing_present` is severely imbalanced, and that -- not a shortage of examples -- is why it failed through `best_pilot_augmented_1932`: its 93.62% holdout accuracy was exactly 44/47, the score of a predictor that answers `drawing` unconditionally. Adding real examples did not fix it; oversampling the class, together with reference-only pages photographed in varied settings, did. The active checkpoint catches both stimulus-only holdout pages; the remaining miss is a photo with no page in frame. See `pentagon/pilot_test_orientation_results.md` and `pentagon/pilot_test_oversample_results.md`.
- If `drawing_present=no_drawing`, leave `two_shapes`, `overlapping`, `center_four`, `5_sides_left`, and `5_sides_right` blank.
- If `drawing_present=drawing`, `two_shapes` is required.
- If a drawing has more than two equal/substantive shapes, label `two_shapes=not_two_shapes` and leave all downstream heads blank.
- A small extra piece does not change this: if the participant drew two shapes plus a minor connecting or central figure, label `two_shapes=two_shapes` and score the two main shapes. A single elongated figure, or one shape plus an unrecognizable scribble, is `not_two_shapes`.
- If `two_shapes=not_two_shapes`, leave `overlapping`, `center_four`, `5_sides_left`, and `5_sides_right` blank.
- If `two_shapes=two_shapes`, score `overlapping`, `5_sides_left`, and `5_sides_right`.
- If `overlapping=not_overlapping`, leave `center_four` blank but still score the left/right side-count heads.
- If `overlapping=overlapping`, score `center_four` as either `center_four` or `not_center_four`.
- `overlapping` requires the outlines to cross. Two shapes that only touch, or share a boundary, are `not_overlapping`. A single line of one shape passing through the other counts as `overlapping`.
- If part of the drawing is outside the photo, label what can be seen and leave blank any head that cannot be judged. Such a row has no final score and is left out of pass/fail accuracy.

For `5_sides_left` and `5_sides_right`, score the side count literally. A coherent closed shape with five distinct sides should be labeled `five_sides` even if it is irregular, rotated, distorted, or does not visually resemble the reference stimulus. Do not use "looks like the reference image" as a hidden side-count criterion. Label `not_five_sides` only when the shape is open, not coherent enough to count as a shape, or does not credibly have five distinct sides.

## Commands

`pentagon/train_data.csv` (446 rows) and `pentagon/test_data.csv` (48 rows) follow the workbook and the fixed `holdout_expanded_v1.csv` split, so `test_data.csv` is the fixed holdout and the two files never share a filename.

Build the orientation-augmented, oversampled training set, then train. The build step writes six upright variants of each drawing to `pentagon/augmented_images/` (git-ignored) with left/right labels transformed per variant, and repeats the rare-class rows:

```bash
python build_pentagon_augmented_csv.py --labels_csv ./pentagon/train_data.csv \
    --image_out_dir ./pentagon/augmented_images \
    --output_csv ./pentagon/train_augmented_deploy.csv \
    --oversample drawing_present=no_drawing:3 center_four=not_center_four:2 \
    --quarter_turn_sides keep_if_equal --skip_missing
python dinov2_pentagon_classifier.py --mode train --image_dir . \
    --labels_csv ./pentagon/train_augmented_deploy.csv \
    --save_dir ./pentagon/checkpoints/deploy \
    --batch_size 8 --lp_epochs 5 --ft_epochs 3 --seed 42
```

The active checkpoint is that run's `final_model.pt`, copied to `pentagon/checkpoints/pentagon_score_v1_3384.pt` with two fields added: `training_notes`, and `score_calibration = {"center_four": 2.0}`, which records the oversampling factor that scoring has to undo.

Inference at the current operating point:

```bash
python dinov2_pentagon_classifier.py --mode inference --image_dir ./test \
    --model_path ./pentagon/checkpoints/pentagon_score_v1_3384.pt \
    --output_csv pentagon_predictions.csv
```

`--score_rule min` is the default: every criterion must clear the threshold. It mirrors the conjunctive rubric and names which criterion failed. `--score_rule product` thresholds the joint pass probability instead; it ranks slightly better (AUC +0.03, 95% CI crossing zero) and is the better choice for ordering a manual-review queue, but its threshold does not transfer between models, so it is not the decision rule. Every row carries a `pass_probability` column either way.

The default threshold is `0.70`, and it applies to all six heads: a page passes the `drawing_present` gate only when P(drawing) is at least 0.70. Cross-validated accuracy is flat between 0.60 and 0.70, so the choice was made on the kind of error. At `0.70` false passes and false fails are nearly equal (31 and 30 of 401), which keeps the reported pass rate unbiased; `--score_threshold 0.60` fails fewer good drawings (sensitivity 91.7%) but passes about one failing drawing in five and overstates the pass rate by roughly a quarter. Under `min`, `0.50` is the plain most-likely-answer rule, which over-passes.

One threshold for every head is deliberate. Tuning six separate cutoffs looked better in-sample (85.5%) and was worse out of fold (80.5% against 83.0%). The gate at `0.70` is the exception that held up: all five folds chose it, and it fails 36 of 37 blank pages while costing no true pass.

`--score_calibration` defaults to `checkpoint`: a head trained with its negative class repeated k times scores positives too low, and scoring undoes that with `k*p / (k*p + 1 - p)` using the factors saved in the checkpoint. Only `center_four` is corrected; `drawing_present` is left alone because the gate relies on that shift. Checkpoints without the field are scored as before.

Evaluate a checkpoint against a labeled holdout:

```bash
python evaluate_pentagon_holdout.py \
    --model_path ./pentagon/checkpoints/pentagon_score_v1_3384.pt \
    --labels_csv ./pentagon/test_data.csv \
    --out_dir ./pentagon/eval/deploy
```

This sweeps argmax plus thresholds `0.60/0.65/0.70/0.75`, reports both the clean 47-row and full 48-row holdout, and writes per-head component accuracy and an error-review CSV.

## Pilot Sanity Checks

These are pilot checks only, not final validation metrics. They confirm that labels, images, training, inference, dependency masking, and scoring work end to end.

Early pilots used a fixed 18-image holdout. Current pilots use `pentagon/holdout_expanded_v1.csv`, a stratified 48-row fixed holdout with 24 Cuba and 24 Rep Dom images. Headline clean metrics exclude `1751029530638.jpg`, which has `two_shapes=two_shapes` but unresolved downstream component labels.

The current dependency-masked pilot keeps downstream blanks as missing labels. This is methodologically preferable to forcing failed-gate rows into negative classes, but it also means some heads, especially `center_four`, are trained on fewer rows.

| Pilot | Rows | Train rows | Holdout | Training setting | Operating rule | Final score accuracy | Balanced accuracy | Sensitivity | Specificity | Notes |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| Initial smoke test | 91 | 73 | 18 | 1 LP + 1 LoRA | argmax | 55.6% | 53.2% | not recorded | not recorded | Overcalled passing drawings; 4 false positives and 4 false negatives. |
| Updated smoke test | 111 | 93 | 18 | 1 LP + 1 LoRA | argmax | 72.2% | 64.3% | not recorded | not recorded | More conservative; 0 false positives but 5 false negatives. |
| Cleaned pilot | 151 | 132 | 18 | 1 LP + 1 LoRA | argmax | 77.8% | 74.0% | not recorded | not recorded | Excluded one inconsistent row before training. |
| Stronger cleaned pilot | 157 | 136 | 18 | 5 LP + 3 LoRA | argmax | 83.3% | 83.8% | not recorded | not recorded | Best fixed-18 result, but it predated dependency masking. |
| Dependency-masked pilot | 173 | 155 | 18 | 5 LP + 3 LoRA | argmax | 61.1% | 60.4% | not recorded | not recorded | Correctly masked no-overlap `center_four`; default threshold became positive-biased on the tiny holdout. |
| Dependency-masked pilot | 202 | 184 | 18 | 5 LP + 3 LoRA | argmax | 66.7% | 62.3% | 42.9% | 81.8% | Confusion matrix: TP=3, FP=2, TN=9, FN=4. |
| Augmented expanded pilot | 359 | 311 | 47 clean / 48 total | 5 LP + 3 LoRA | threshold `0.70` | 76.6% | 76.1% | 71.4% | 80.8% | Current best pilot against corrected expanded-holdout labels. Default argmax was 66.0% accuracy / 67.9% balanced accuracy. |
| Final targeted retrain | 370 | 322 | 47 clean / 48 total | 5 LP + 3 LoRA | best LP threshold sweep | 63.8% | 61.4% | 38.1% | 84.6% | Did not improve. Best LoRA threshold result was 63.8% accuracy / 60.9% balanced accuracy at threshold `0.60`. |
| EXIF-upright retrain | 370 | 322 | 47 clean / 48 total | 5 LP + 3 LoRA | `min` 0.60 | 76.6% | 75.6% | 66.7% | 84.6% | Same labels and schema, images uprighted. Argmax balanced accuracy jumped 67.9% to 74.6%, but the side-count heads did not recover on their own. AUC 0.817. |
| Orientation-augmented | 370 | 1932 | 47 clean / 48 total | 5 LP + 3 LoRA | `min` 0.70 | 78.7% | 78.5% | 76.2% | 80.8% | 322 drawings x 6 orientation variants. Side-count heads reached 85.0% / 82.5%. AUC 0.899. |
| Oversampled | 399 | 2580 | 47 clean / 48 total | 5 LP + 3 LoRA | `min` 0.70 | 83.0% | 81.9% | 71.4% | 92.3% | 336 drawings x 6 variants, `no_drawing` 3x and `not_center_four` 2x. `center_four` caught 3/5 negatives, `drawing_present` 1/3. AUC 0.918. |
| Oversampled + new staged images | 414 | 2796 | 47 clean / 48 total | 5 LP + 3 LoRA | `min` 0.70 | 85.1% | 84.2% | 76.2% | 92.3% | 351 drawings x 6 variants, same oversampling. `center_four` 3/5 negatives, `drawing_present` 2/3. AUC 0.914. |
| + first fresh batch, quarter-turn side labels | 464 | 3180 | 47 clean / 48 total | 5 LP + 3 LoRA | `min` 0.60, calibrated | 80.9% | 81.8% | 90.5% | 73.1% | 401 drawings. `best_pilot_final_3180`; scored 80.0% on the blind batch of 30. Holdout AUC 0.912; 85.1% at 0.70. |
| **+ blind batch (active)** | 494 | 3384 | 47 clean / 48 total | 5 LP + 3 LoRA | `min` 0.70 on all six heads, calibrated | **93.6%** | **93.3%** | 90.5% | 96.2% | 431 drawings. `pentagon_score_v1_3384`. Holdout AUC 0.967. Quote cross-validation (84.8%), not this row. |

Interpretation:

- The pipeline is trainable and the current labels/images are usable, but this is still a data-limited research model; do not use these metrics for reporting as validation performance.
- The expanded holdout should remain fixed for future pentagon pilots. Add new examples only to the training pool unless deliberately creating a new frozen holdout version.
- The active model is `pentagon/checkpoints/pentagon_score_v1_3384.pt`, scored with the calibrated `min` rule at `0.70` on all six heads: TP=19, FP=1, TN=25, FN=2 on the clean 47-row expanded holdout. The 359-row checkpoint, re-evaluated against corrected August 5 labels, gave TP=15, FP=5, TN=21, FN=6 at `0.70`.
- The final 370-row targeted retrain is documented in `pentagon/pilot_test_final_370_results.md`, but it should not replace the 359-row checkpoint. Its best clean expanded-holdout accuracy was 63.8%, and its side-count heads regressed.
- The August 5 re-verification retrained that 322-row pool from scratch and reproduced the regression exactly, so it is a deterministic property of the data, not a seed artifact. The damage is concentrated in `5_sides_right`, which falls from 75.0% to 55.0%, dragging sensitivity at threshold `0.70` from 71.4% down to 19.0%. The 11 examples added in that batch (`center_not_four*`, `no_overlap*`, `both_not5*`) were all negatives; the next data round needs matching positives for the side-count heads rather than more failure cases.
- Side counting has been the bottleneck throughout. Through the 359-row checkpoint both side-count heads sat at 75.0% on the holdout; in cross-validation of the final recipe they are 87.4% and 81.8%, and drawings whose only flaw is a non-five-sided shape are still the largest source of false passes. See `pentagon/cross_validation_results.md` for per-head figures; holdout component accuracies for the active checkpoint are `drawing_present` 95.7%, `two_shapes` 93.2%, `overlapping` 95.0%, `center_four` 94.4%, `5_sides_left` 87.5%, and `5_sides_right` 90.0%.
- The operating rule is the calibrated `min` rule at `0.70` on all six heads. Cross-validation cannot separate 0.60 from 0.70 on accuracy; `0.70` was chosen because it balances the two error types and so keeps the pass rate unbiased, and because false passes are the costlier error for a cognitive screen.
- The pentagon wrapper applies no random horizontal flips at training time because an un-swapped flip corrupts left/right labels; flips enter only through the pre-built orientation variants, whose side-count labels are swapped to match.
- Current training-pool label counts, for the `431` drawings with an image on disk: `262` final-score fails and `169` final-score passes. Non-blank counts are `431` for `drawing_present`, `394` for `two_shapes`, `354` for `overlapping`, `308` for `center_four`, and `354` / `353` for the side-count heads; `37` rows are `no_drawing` and `59` are `not_center_four`.
- Current expanded-holdout label counts: `27` final-score fails and `21` final-score passes. The clean headline holdout has `47` rows after excluding the unresolved downstream row.

Detailed results:

- `pentagon/pilot_test_augmented_359_results.md`
- `pentagon/pilot_test_final_370_results.md`
- `pentagon/pilot_test_orientation_results.md`
- `pentagon/pilot_test_oversample_results.md`
- `pentagon/cross_validation_results.md`

## Startup Checklist

- [ ] Confirm the source instrument and item name; current assumption is an overlapping pentagons copy task.
- [ ] Confirm the exact pass/fail scoring rule from the form or study protocol.
- [ ] Finalize the label dimensions and allowed categories.
- [ ] Decide how to label blank pages and non-pentagon drawings.
- [ ] Create a written labeling guide with positive, negative, and borderline examples.
- [ ] Collect image files and update CSV paths relative to `--image_dir` or as absolute paths.
- [ ] Split labels into `pentagon/train_data.csv` and `pentagon/test_data.csv`.
- [ ] Label at least a small pilot set with two reviewers and reconcile disagreements.
- [ ] Train a smoke-test model with small epochs, for example `--lp_epochs 1 --ft_epochs 1`.
- [ ] Run inference on the held-out test set and save metrics in this README.
- [ ] Add representative example images under `pentagon/examples/` after de-identification.

## Notes

The current script reuses the cube training engine to avoid duplicating the full LP-FT pipeline. If the pentagon schema stabilizes, the next cleanup step is to extract shared classifier code into a reusable module.
