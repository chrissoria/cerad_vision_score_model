# Pentagon Orientation Pilot Results

Date: 2026-08-06

## Summary

The pentagon side-count heads were not limited by data volume or by the label
schema. They were limited by an image-loading bug: `284` of `370` corpus images
carry EXIF `Orientation=6` ("rotate 90 degrees CW to display"), and PIL does not
apply EXIF orientation. Every model trained before this date saw those pages
rotated 90 degrees, while whoever labelled them — using any ordinary image
viewer, all of which honour EXIF — saw them upright.

Only two heads depend on which way the page is turned, and those two were the
worst heads in every earlier pilot:

| Head | Orientation-dependent | Accuracy before |
| --- | --- | ---: |
| `drawing_present` | no | 93.6% |
| `two_shapes` | no | 90.9% |
| `overlapping` | no | 87.5% |
| `center_four` | no | 86.1% |
| `5_sides_left` | **yes** | 75.0% |
| `5_sides_right` | **yes** | 75.0% |

Rotating a portrait page 90 degrees CCW — which is what the stored pixels are —
maps the upright left/right pair onto a vertically stacked pair. Assigning
"left" by horizontal centre on a vertically stacked pair is close to arbitrary,
which is why the model was near chance on exactly the rows where left and right
differ.

## Evidence Before Retraining

Two independent checks, both on the pinned 359-row checkpoint:

- Transposing the model's left/right predictions **improved** accuracy on the
  7 holdout rows where the two side labels differ: 35.7% as-is versus 64.3%
  swapped. As-labelled performance was below chance.
- Manual adjudication of two unambiguous asymmetric drawings
  (`1721238086749`, `1707316019977`) confirmed the recorded labels are correct
  in the **upright** frame, not the stored frame.

## Experiments

| Run | Change | Holdout AUC (min) | Accuracy | Notes |
| --- | --- | ---: | ---: | --- |
| Baseline | none (rotated images) | 0.775 | 76.6% @ 0.70 | Pinned checkpoint, `best_pilot_359_threshold070`. |
| Count-head schema | `5_sides_left`+`5_sides_right` collapsed to a 3-class count | n/a | 55.3% | **Failed.** See below. |
| Count-head + flips | as above, horizontal flips enabled | n/a | 57.5% | Also failed; head predicted `both_five` for 38 of 40 rows. |
| EXIF-upright | images uprighted, schema unchanged | 0.817 | 76.6% @ 0.60 | Argmax balanced accuracy 67.9% to 74.6%. Side-count heads did not recover alone. |
| **Orientation-augmented** | upright + 6 variants per drawing | **0.899** | **78.7% @ 0.70** | Active checkpoint. |

### Why the count-head schema failed

Collapsing the two side-count heads into one order-invariant 3-class head
(`none_five` / `one_five` / `both_five`) preserves the 0-5 score exactly, since
the rubric never asks which shape is which. It still lost badly: `both_five`
accuracy fell from 72.5% to 50.0%, and the `one_five` class was **never predicted
once** despite 78 training examples.

Two binary heads ask two concrete, localised questions and supply two independent
supervision signals per image. One 3-class head asks the model to evaluate both
shapes and compare them, from a single output, with no way to indicate which
shape it means. The decomposition was not the problem; the frame was.

### Orientation augmentation

Each of the 322 training drawings is emitted in six variants, with labels
transformed per variant rather than copied:

| Variant | Orientation-invariant heads | `5_sides_left` / `5_sides_right` |
| --- | --- | --- |
| 0 degrees | unchanged | unchanged |
| 180 degrees | unchanged | **swapped** |
| horizontal flip | unchanged | **swapped** |
| vertical flip | unchanged | unchanged |
| 90 / 270 degrees | unchanged | **blanked** (undefined; masked from the loss) |

This yields 1932 rows, 1116 of them carrying side-count labels versus 279 before.
The left-right swap also removes a standing class imbalance: the two heads were
73.5% and 66.3% positive; afterwards both are 69.6% and exactly symmetric.

Horizontal flips are label-safe here only because the swap accompanies them. The
earlier decision to disable flips outright was correct for the un-swapped schema.

## Two Methodological Findings

**Row-level splitting leaked, but not into the holdout.** The augmented set holds
six variants of each drawing, and the original splitter divided by row, so a
drawing's 0-degree copy could train while its 180-degree copy validated. That
inflated *validation* (87.46% versus 80.84% once fixed) but never touched the
holdout, whose 48 images were absent from every training set. Holdout numbers
from the row-split run are therefore honest. `resolve_split_groups` in the shared
engine now keeps variants together; ungrouped datasets are unaffected.

Counter-intuitively the grouped rerun scored **worse** on the holdout
(AUC 0.808 versus 0.899) because a grouped split trains on 257 distinct drawings
instead of ~322. At this corpus size, withholding 20% of distinct drawings costs
more than the leak did. Use the grouped split for honest validation; train the
final model on everything.

**Threshold calibration on validation did not transfer.** Calibrating on the
clean grouped validation split selected `0.30`, which yields 59.6% on the holdout
against a holdout-optimal 74.5% at `0.65`. With 65 validation drawings and 20
passes the balanced-accuracy curve is flat from 0.30 to 0.45 and the pick is
noise. At this data scale the operating point should be chosen from the cost of
a false pass versus a false fail, not by maximising a metric on 47 or 65 rows.
Grouped k-fold cross-validation is the only way to get a calibrated threshold and
an unbiased estimate from this much data.

## Remaining Failure Modes

At `min` 0.70 the active checkpoint makes 10 errors on the clean 47-row holdout.

- **3 false positives are `no_drawing` pages** — every no-drawing row in the
  holdout. Two of the three show the **printed stimulus only**: a geometrically
  perfect pair of overlapping pentagons with no participant copy. Every component
  head is correct about those pixels; the only thing separating them from a
  passing drawing is that the lines are printed rather than hand-drawn. The third
  is a photograph of the participant in which the page was never in frame.

  The cause is **class imbalance, not missing or unrepresentative data**. The
  training pool already contained 8 real photographs of pentagon stimulus-only
  pages (`no_drawing_pentagon1-8.jpeg`), which are exactly the right examples.
  But at 8 of 322 rows (2.5%), answering `drawing` unconditionally is a
  near-optimal solution to the loss, and that is what the head learned: its
  93.62% holdout accuracy is precisely 44/47, the score of a constant predictor,
  with all 3 no-drawing rows wrong.

  Adding 18 further real no-drawing photographs on 2026-08-06 raised the class to
  7.6% of rows and did **not** help — validation accuracy for the head (91.9%)
  stayed below that run's own constant-predictor baseline (92.4%). Oversampling
  `no_drawing` rows to 24.9% moved it to 93.1% against a 75.1% baseline, the
  first evidence of the head actually discriminating the class. Prefer class
  weighting or oversampling over collecting more examples here; the labels were
  never the bottleneck.
- **5 false negatives are near-threshold**, failing on `center_four` at
  0.636-0.653 or `overlapping` at 0.619-0.675. These are calibration, not
  recognition.
- **`center_four` is now the weakest scoring head** at 83.3%, having been
  overtaken by the repaired side-count heads.

## Reproduction

```bash
python evaluate_pentagon_holdout.py \
    --model_path ./pentagon/checkpoints/best_pilot_augmented_1932.pt \
    --labels_csv ./pentagon/test_data.csv \
    --out_dir ./pentagon/eval/augmented_1932
```

The checkpoint records `exif_transpose: True`, so inference uprights images to
match training. Checkpoints without that field predate the fix and are loaded
sideways, matching how they were trained. Verified: evaluating the active
checkpoint directly against the raw Drive paths in `test_data.csv` reproduces the
pre-uprighted staging run to within JPEG re-encoding noise (AUC 0.899 versus
0.901).
