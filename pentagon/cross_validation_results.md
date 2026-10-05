# Pentagon Cross-Validation Results

Two grouped 5-fold cross-validations were run on 2026-10-03. The second is the one
to quote; the first is kept below because it is what exposed the remaining errors.

In both, every trainable drawing is held out exactly once and all orientation
variants and oversampled copies of a drawing stay in one fold. The fixed 48-row
holdout is not used. Fold models train on 80% of the drawings, so the figures are
slightly pessimistic for a model trained on all of them.

## Final Recipe (401 drawings)

Recipe: six orientation variants, `no_drawing` 3x and `not_center_four` 2x,
side-count labels kept on quarter-turn variants when both shapes agree, 5 LP + 3
LoRA epochs, seed 42. Scoring: `center_four` corrected for its 2x oversampling
(`score_calibration`), then the `min` rule.

```bash
python build_pentagon_augmented_csv.py --labels_csv ./pentagon/train_data.csv \
    --image_out_dir ./pentagon/augmented_images --output_csv ./pentagon/train_augmented_final.csv \
    --oversample drawing_present=no_drawing:3 center_four=not_center_four:2 \
    --quarter_turn_sides keep_if_equal --skip_missing
python cross_validate_pentagon.py --mode run --augmented_csv ./pentagon/train_augmented_final.csv \
    --out_dir ./pentagon/eval/cv5_final --ckpt_dir ./pentagon/checkpoints/cv5_final \
    --score_calibration center_four=2.0
python cross_validate_pentagon.py --mode summarize --out_dir ./pentagon/eval/cv5_final
```

401 held-out drawings: 334 participant photos (163 Cuba, 171 Rep Dom) and 67
staged; 157 passes. The pool is the 351 drawings of the first run plus the first
fresh batch of 50.

- AUC, `min` combiner: **0.882**, bootstrap 95% CI [0.850, 0.913].
- Nested accuracy (threshold picked on the other four folds; `0.60` in four folds,
  `0.70` in one): **83.0%**, 95% CI [79.3%, 86.5%].

| Subset, rule | n | Accuracy | Sensitivity | Specificity | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All, nested | 401 | 83.0% | 86.0% | 81.1% | 46 | 22 |
| Participant photos, nested | 334 | 83.5% | 85.4% | 82.1% | 34 | 21 |
| All, fixed `min` 0.60 | 401 | 84.0% | 91.7% | 79.1% | 51 | 13 |
| All, fixed `min` 0.70 | 401 | 84.5% | 80.9% | 86.9% | 32 | 30 |
| Participant photos, fixed 0.70 | 334 | 84.7% | 81.2% | 87.4% | 24 | 27 |

Accuracy is flat from 0.60 to 0.70. `0.60` (the code default) fails few good
drawings and passes about one bad drawing in five; `0.70` evens the two error
types out. By country, participant photos score 81.6% (Cuba) and 88.3% (Rep Dom)
at 0.60. One row with an unjudgeable side count is counted as a fail.

| Head (argmax) | n | Negatives | Majority | Accuracy | Gain | Neg. recall | Pos. recall | AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `drawing_present` | 401 | 37 | 90.8% | 99.0% | +8.2 | 34/37 | 363/364 | 0.996 |
| `two_shapes` | 364 | 39 | 89.3% | 96.7% | +7.4 | 28/39 | 324/325 | 0.913 |
| `overlapping` | 325 | 42 | 87.1% | 92.6% | +5.5 | 27/42 | 274/283 | 0.930 |
| `center_four` | 283 | 55 | 80.6% | 83.7% | +3.2 | 36/55 | 201/228 | 0.890 |
| `5_sides_left` | 325 | 81 | 75.1% | 87.4% | +12.3 | 54/81 | 230/244 | 0.908 |
| `5_sides_right` | 324 | 114 | 64.8% | 81.8% | +17.0 | 63/114 | 202/210 | 0.837 |

Every head now beats its majority baseline, `center_four` included.

True fails, by what was actually wrong, and the share correctly failed:

| What was wrong | n | Caught at 0.60 | Caught at 0.70 |
| --- | ---: | ---: | ---: |
| Not two shapes | 39 | 100% | 100% |
| Not overlapping | 42 | 98% | 100% |
| Blank page | 37 | 92% | 97% |
| Bad crossing + side count | 37 | 86% | 92% |
| Bad crossing only | 18 | 67% | 72% |
| **Side count only** | 70 | **50%** | **69%** |

Drawings whose only flaw is a shape that is not five-sided remain the main source
of false passes, and they are where `0.70` buys the most.

### Operating rule adopted 2026-10-04: `min` 0.70 on all six heads

The tables above use the plain most-likely answer for the `drawing_present` gate.
The adopted rule requires the gate to clear the same threshold as the scoring
heads. Re-scoring the same held-out predictions (`pentagon/eval/cv5_final/summary.txt`;
the earlier summary is kept as `summary_gate_at_050.txt`):

| Rule | n | Accuracy | Sensitivity | Specificity | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `min` 0.70, gate included | 401 | **84.8%** (95% CI 81-88%) | 80.9% | 87.3% | 31 | 30 |
| same, participant photos | 334 | 85.0% | 81.2% | 87.9% | 23 | 27 |
| `min` 0.60, gate included | 401 | 84.0% | 91.7% | 79.1% | 51 | 13 |

AUC with the gate in the `min` score is 0.921 (95% CI 0.894-0.945); blank pages
now rank at the bottom. At 0.70 the model passes 158 drawings against 157 true
passes, so the pass rate is unbiased; at 0.60 it passes 195.

Why 0.70 for the gate: with P(drawing) >= 0.70 required, 36 of 37 blank pages fail
the gate (34 at 0.50) and 5 of 364 real drawings do (1 at 0.50), none of them a
true pass; at 0.80, 18 real drawings fail it, 9 of them true passes. All five
folds chose 0.70 for the gate when the six cutoffs were tuned separately.

Why not six separate cutoffs: tuned by coordinate descent on balanced accuracy,
they reach 85.5% in-sample and 80.5% out of fold, against 83.0% out of fold for a
single tuned threshold. The `center_four` cutoff ranged from 0.35 to 0.60 across folds.

### The survey's two criteria

The score is reported as the survey scores it: (a) two five-sided figures that overlap,
(b) a four-sided crossing, one point only when both are met. On the same 401 held-out
drawings at `0.70`:

| | Met in the labels | Accuracy | Sensitivity | Specificity | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) two pentagons overlapping | 175 | 85.3% | 88.0% | 83.2% | 38 | 21 |
| (b) crossing is four-sided | 228 | 84.8% | 82.5% | 87.9% | 21 | 40 |
| Score: (a) and (b) | 157 | 84.8% | 80.9% | 87.3% | 31 | 30 |

On the blind batch of 30: (a) 80.0%, (b) 80.0%, score 80.0%.

## Blind Test (30 fresh drawings)

`pentagon/fresh_test_v2_labeled.csv`: 15 Rep Dom and 15 Cuba images drawn at random
from `pent_pic`, never used before, labeled without seeing model output, scored by
`best_pilot_final_3180.pt` (trained on the 401 drawings above). The six errors, and so the
figures below, are the same at `min` 0.60 and at the adopted `min` 0.70 with the gate included.

- Accuracy **80.0%** (24/30), 95% CI [63%, 90%]; sensitivity 83.3% (10/12),
  specificity 77.8% (14/18); AUC 0.931. The same 80.0% at 0.70.
- Four false passes: three drawings with a shape that is not five-sided (one on a
  sideways page) and one three-shape drawing. Two false fails: a neat drawing on a
  plain page with no printed stimulus, scored `no_drawing` (P(drawing) 0.18), and a
  side-count head at 0.60.
- `center_four` kept all 21 four-sided crossings.

An earlier batch of 50 (`pentagon/fresh_test_v1_labeled.csv`), labeled with model
output visible and scored by `best_pilot_oversample_2796` at 0.70 with no
calibration, gave 69.4% with sensitivity 45.5%: `center_four` scored good crossings
too low after its negatives were oversampled. That result is what motivated the
score calibration and the 0.60 default, so it is a development result, not a test.

## First Run (351 drawings, `best_pilot_oversample_2796` recipe, no score calibration)

Outputs: `pentagon/eval/cv5/`. Run with `python cross_validate_pentagon.py --mode run --score_calibration none`.

### Final Score

351 held-out drawings (284 participant photos, 67 staged), 135 passes.

- AUC, `min` combiner: **0.866**, bootstrap 95% CI [0.829, 0.902].
- Threshold chosen on the other four folds: `0.60` in every fold.
- Nested accuracy at that threshold: **84.0%**, 95% CI [80.1%, 87.7%].

| Subset, rule | n | Accuracy | Balanced | Sensitivity | Specificity | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All, nested (`min` 0.60) | 351 | 84.0% | 84.8% | 88.1% | 81.5% | 40 | 16 |
| Participant photos, nested | 284 | 84.2% | 84.7% | 88.5% | 80.9% | 31 | 14 |
| Staged, nested | 67 | 83.6% | 84.0% | 84.6% | 83.3% | 9 | 2 |
| All, fixed `min` 0.70 | 351 | 82.9% | 80.8% | 71.9% | 89.8% | 22 | 38 |
| Participant photos, fixed 0.70 | 284 | 83.8% | 82.5% | 73.0% | 92.0% | 13 | 33 |

Accuracy is flat between 0.60 and 0.70; the choice is a trade. `0.60` balances the
two error types. `0.70` halves false passes (40 to 22) at the cost of more than
doubling false fails (16 to 38). By country, participant photos score 80.4% (Cuba,
n=138) and 87.7% (Rep Dom, n=146) at 0.60, and 82.6% / 84.9% at 0.70.

The fixed holdout's accuracy (85.1% at 0.70) was close to this; its AUC (0.914)
was optimistic.

### Per Head (argmax, pooled)

| Head | n | Negatives | Majority | Accuracy | Gain | Neg. recall | Pos. recall | AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `drawing_present` | 351 | 37 | 89.5% | 98.6% | +9.1 | 34/37 | 312/314 | 0.997 |
| `two_shapes` | 314 | 35 | 88.9% | 97.1% | +8.3 | 27/35 | 278/279 | 0.942 |
| `overlapping` | 279 | 38 | 86.4% | 88.5% | +2.2 | 16/38 | 231/241 | 0.879 |
| `center_four` | 241 | 41 | 83.0% | 81.7% | -1.2 | 17/41 | 180/200 | 0.828 |
| `5_sides_left` | 279 | 68 | 75.6% | 83.2% | +7.5 | 37/68 | 195/211 | 0.856 |
| `5_sides_right` | 279 | 96 | 65.6% | 80.6% | +15.1 | 53/96 | 172/183 | 0.851 |

`drawing_present` and `two_shapes` are solid; the weak `two_shapes` reading on the
holdout (1 of 4 negatives) was a small-sample artifact. `center_four` separates
the classes (AUC 0.83) but at argmax does not beat the majority baseline: it
catches 17 of 41 bad crossings and wrongly rejects 20 of 200 good ones. The
holdout's "3 of 5, gain +2.8" was within noise.

### Where The Errors Are

True fails, by what was actually wrong, and the share correctly failed:

| What was wrong | n | Caught at 0.60 | Caught at 0.70 |
| --- | ---: | ---: | ---: |
| Not two shapes | 35 | 100% | 100% |
| Not overlapping | 10 | 100% | 100% |
| Not overlapping + side count | 28 | 93% | 100% |
| Blank page | 37 | 95% | 95% |
| Bad crossing + side count | 25 | 88% | 92% |
| Bad crossing only | 16 | 56% | 81% |
| **Side count only** | 65 | **60%** | **77%** |

The gates are no longer the problem. The remaining errors are fine geometry:
drawings whose only flaw is a shape that is not five-sided account for 26 of the
40 false passes at 0.60 (15 of 22 at 0.70), and bad-crossing-only drawings for 7
(3). False fails come from the same heads being unsure on good drawings: at 0.70,
26 of 38 are a side-count head scoring lowest and 10 are `center_four`.

## Independent Test Against The Rescoring Sheet (2026-10-04)

Not a cross-validation, but it is now the figure to quote, so it is recorded here.
The study data holds a separate 0/1/2 rescoring of the pentagon photos
(`ty_pent_scoring_in_{DR,CU}.xlsx`, `cs_40_ty`; 2 = pass). 1,840 of those drawings had
never been labeled here. They were split at random (seed 20261004, balanced by country
and score) into a locked test half of 918 and a mining half of 922 before any model was
run on them. Images were EXIF-uprighted and downscaled to 1024 px as the training
images are.

| Locked test half (918) | `pentagon_score_v1_3384` | `pentagon_score_v2_3804` |
| --- | ---: | ---: |
| Agreement with the sheet | 81.7% (95% CI 79-84%) | 82.4% (95% CI 80-85%) |
| Sensitivity / specificity | 85.2% / 78.7% | 80.0% / 84.4% |
| False passes / false fails | 105 / 63 | 77 / 85 |
| AUC of `pass_probability` | 0.896 | 0.904 |
| Rep Dom (430) | 87.2% | 87.4% |
| Cuba (488) | 76.8% | 77.9% |
| Passed, of sheet score 0 / 1 / 2 (277 / 216 / 425) | 16 / 89 / 362 | 18 / 59 / 340 |

Paired difference v2 minus v1: +0.7 points (bootstrap 95% CI -1.9 to +3.2); v2 corrected
70 drawings and broke 64 (sign test p = 0.67). Interviewers' field scores (`cs_32_old`)
agree with the sheet on 83.6% of the 877 test drawings that have one (Rep Dom 84.5%,
Cuba 82.8%). Across all sources, on drawings that have both: our labels against the
sheet 94.2% (n=295), our labels against interviewers 80.9% (n=361).

Earlier checkpoints on the same locked half (none was chosen or tuned on it):
`best_pilot_augmented_1932` 78.5%, `min`-combiner AUC 0.871; `best_pilot_oversample_2796`
78.5%, 0.881; `pentagon_score_v1_3384` 81.7%, 0.893; `pentagon_score_v2_3804` 82.4%, 0.901.
Paired bootstrap, v2 minus the August 6 checkpoint: +3.8 points (95% CI +1.1 to +6.8),
AUC +0.030 (95% CI +0.012 to +0.048). v1 minus the October 3 checkpoint: +3.2 points
(95% CI +0.8 to +5.6). `best_pilot_359_threshold070` scored 61.9%, but it was trained on
sideways pages and these images are stored upright, so that figure is not comparable.

v2 is v1's recipe retrained with 60 mining-half drawings labeled blind: 30 the sheet
scored 1 (20 of which v1 passed) and 30 the sheet scored 2 that v1 failed. By our labels,
18 of those 20 passes were wrong (10 on a side count alone, 5 on the crossing alone), and
23 of the 30 fails were good drawings (12 with the crossing check under the cutoff, 9 with
a side count); 6 of the 30 fail on a side count under our rules (one of them a faint
drawing relabeled after a second look) and 1 could not be judged.

Files: `pentagon/eval/sheet_scored/` (split, predictions for both checkpoints, scripts;
git-ignored), `pentagon/sheet_ones_v1_labeled.csv`, `pentagon/sheet_twos_v1_labeled.csv`.

## v3: Cuba Drawings The Sheet Scored 0 (2026-10-04)

Scoring every study photo showed `pentagon_score_v2_3804` agreeing with the sheet's 0s on
57% of Cuba drawings against 83% in Rep Dom, mostly by awarding the four-sided-crossing
point. 33 Cuba mining-half drawings the sheet scored 0 were labeled blind (28 of them
given 1 or 2 by v2): by our labels 29 are 0, three are 1 and one is 2, so the sheet was
right on most. `pentagon_score_v3_4134` is the same recipe on 524 drawings.

| Locked test half (918) | `pentagon_score_v2_3804` | `pentagon_score_v3_4134` |
| --- | ---: | ---: |
| 0/1 agreement with the sheet (pass = 2) | 82.4% | 83.6% (95% CI 81-86%) |
| False passes / false fails | 77 / 85 | 85 / 66 |
| Pass rate (sheet 46.3%) | 45.4% | 48.4% |
| AUC of `pass_probability` | 0.904 | 0.911 |
| Same 0/1/2 score as the sheet | 73.3% | 75.7% |
| Within one point | 96.2% | 96.4% |
| Weighted kappa, 0/1/2 | 0.665 | 0.700 |
| Sheet 0s / 1s / 2s given the same score | 75% / 58% / 80% | 84% / 47% / 84% |
| Cuba: sheet 0s given 0 | 59% | 73% |
| Rep Dom / Cuba 0/1 agreement | 87.4% / 77.9% | 89.3% / 78.5% |

Paired differences, v3 minus v2: 0/1 agreement +1.2 points (95% CI -1.2 to +3.5; fixed 62,
broke 51); exact 0/1/2 +2.4 points (95% CI -0.2 to +5.1; fixed 90, broke 68). The 0/1/2
score is one point when both shapes are five-sided (overlap not required) and one when the
crossing is four-sided. This is the third checkpoint compared on the locked half.
Clean 47-row holdout: 91.5% at `min` 0.70, AUC 0.929.
