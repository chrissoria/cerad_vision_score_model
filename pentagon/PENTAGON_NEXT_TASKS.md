# PentagonScore Next Tasks

Updated: 2026-10-05 (v3 locked; scores merged into the CADAS pipeline; improvement list from the report added). Task list written 2026-08-06; it
supersedes the 2026-08-05 list, whose items are all complete (expanded holdout,
targeted side-count examples, threshold sweep).

## Where Things Stand

**Decision (2026-10-04): settled on `pentagon_score_v3_4134`.** It is the model used for the
CADAS `machine_pent_012` / `machine_pent_score` columns and the pentagon report
(`CADAS/pentagon_report/machine_pent_report.qmd`). No different architecture is planned.
The reasons: it agrees with the careful re-scoring as often as the interviewers' field
scores do (83.6% on the 918 locked drawings), its score relates to age, education and
other cognitive tests as strongly as the human scores do (report section 7), and the last
two retrains each moved accuracy by one to two points, within noise.

If work resumes, change the input before the model: (1) stop cutting to the central
square and use larger pictures, (2) crop to the drawing, (3) only then a different model.
Set aside a fresh test set first, from the roughly 830 unlabeled scored drawings left in
the mining half: the locked half has now compared three checkpoints.

Locked model (2026-10-04): `pentagon/checkpoints/pentagon_score_v3_4134.pt` (524 drawings: v2's 491 plus 33 Cuba drawings the sheet scored 0). It replaced `pentagon/checkpoints/pentagon_score_v2_3804.pt`, described next. A drawing
passes when all six heads, the `drawing_present` gate included, score at least `0.70`
after score calibration. Trained on all 491 trainable drawings: the 431 behind
`pentagon_score_v1_3384` plus 60 from the mining half of the rescoring sheet. Details in
`pentagon/README.md` and `pentagon/cross_validation_results.md`.

Numbers to quote for v3, on the 918 locked test drawings: 0/1 agreement with the sheet 83.6% (95% CI 81-86%), same 0/1/2 score 75.7%, weighted kappa 0.70; Rep Dom 89.3%, Cuba 78.5%. Its weak spot is the sheet's 1s (47% matched). `machine_pent_012` and `machine_pent_score` are merged into the CADAS pipeline for DR and Cuba (`score_cadas_pentagons.py`; rules in `CADAS/docs/machine_pent_score.md`).

Numbers for v2:

- Independent test, 918 unseen participant drawings, against the separate 0/1/2
  rescoring sheet: 82.4% (95% CI 80-85%), sensitivity 80.0%, specificity 84.4%,
  AUC 0.904; Rep Dom 87.4%, Cuba 77.9%. Interviewers' field scores agree with the same
  sheet on 83.6%. `pentagon_score_v1_3384` scored 81.7% on it; the retrain shifted
  errors from false passes to false fails without a measurable gain in accuracy.
  This test half is locked: do not train on it, tune on it, or mine it for examples.
- The two figures below are for the same recipe on the earlier 401-drawing pool.

- Cross-validation, 401 drawings, at that rule: accuracy 84.8% (95% CI 81-88%),
  sensitivity 80.9%, specificity 87.3%, AUC 0.921. False passes and false fails are
  about equal (31 and 30), so the pass rate is unbiased.
- Blind test, 30 fresh random drawings: 80.0% (95% CI 63-90%), sensitivity 83.3%,
  specificity 77.8%.

Per-head state in cross-validation (argmax). **Gain over majority** is the number
that matters.

| Head | n | Negatives | Majority | Accuracy | Gain | Neg. recall | State |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `drawing_present` | 401 | 37 | 90.8% | 99.0% | +8.2 | 34/37 | solid |
| `two_shapes` | 364 | 39 | 89.3% | 96.7% | +7.4 | 28/39 | solid |
| `overlapping` | 325 | 42 | 87.1% | 92.6% | +5.5 | 27/42 | good |
| `5_sides_left` | 325 | 81 | 75.1% | 87.4% | +12.3 | 54/81 | moderate |
| `5_sides_right` | 324 | 114 | 64.8% | 81.8% | +17.0 | 63/114 | moderate |
| `center_four` | 283 | 55 | 80.6% | 83.7% | +3.2 | 36/55 | weakest |

It is a first-pass scorer, not an unsupervised one: it rarely fails a good drawing
and passes roughly one failing drawing in five.

Open items, none of which needs more modeling to call this version done:

- **Side counting.** Drawings whose only flaw is a non-five-sided shape are caught
  69% of the time at `0.70` and are the largest source of false
  passes. More labeled participant drawings of this kind is the lever.
- **Rotated pages.** Sideways and upside-down pages score a few points lower. Keeping
  quarter-turn side labels when both shapes agree did not measurably fix it; a step
  that turns pages upright before scoring is the real fix.
- **Plain pages without the printed stimulus** (mostly Cuba). One neat drawing on such
  a page was scored `no_drawing` in the blind test. The gate was trained on
  stimulus-only pages and can confuse the two.
- **Task 4**, pages with no page in frame or a cut-off drawing: still needs a policy.
- **Human benchmark.** Now available (report section 6). Chris's labels and Ty's
  rescoring, made independently, give the same 0/1 score on 0.94 of the 284 drawings not
  picked from Ty's scores (kappa 0.87); 0.89 (kappa 0.75) on the 83 that were. Quote the
  284. They are not a random sample, and the two used different procedures (six checks
  against a direct 0 to 2 score).
- **Task 7**, retraining circle and cube with EXIF-upright loading, and **Task 8**,
  committing: not started.
- **Ideas parked on 2026-10-04**, all aimed at small or off-centre drawings and side
  counting. The model sees the central square of each photo at 224 pixels, so a drawing
  is often under 100 pixels wide and one near the edge of the frame is cut out entirely.
  In order of expected payoff: (1) stop cutting to the central square and/or feed larger
  pictures (448 px); (2) crop to the drawing with a detector, which needs a guard against
  boxing the printed reference figure; (3) contrast standardisation for faint pencil.
  Compare these by cross-validation on the training pool, not on the locked test half.
- 862 scored drawings remain in the mining half (`pentagon/eval/sheet_scored/split.csv`)
  for further hard-example batches; 35 sheet-2 drawings v1 failed and 62 sheet-1 drawings
  it passed are still unlabeled there.
- The Qwen zero-shot comparison (`qwen_zero_shot_pentagon.py`) is shelved (2026-10-04).
  Run on all 479 labeled images, Qwen3-VL-2B answered "yes" to nearly everything:
  0/40 blank pages, 0/44 not-two-shapes and 0/50 non-overlapping drawings caught,
  crossing AUC 0.54. The downloaded weights were removed; the script and its answers
  (`pentagon/eval/qwen_zero_shot/`) are kept in case fine-tuning is tried later.

The tasks below are the 2026-08-06 list with status notes; Tasks 1, 3 and 5 are done.

## Improvement Tasks From The CADAS Report (2026-10-05)

Written from the pentagon report (`CADAS/pentagon_report/machine_pent_report.qmd`) and a
breakdown of the v3 scores against Ty's rescoring. v3 stays locked; these are for a future
round. Everything is on the 0/1 score, with Ty's counted as 1 when he scored 2. "Unseen"
means drawings v3 did not train on that Ty scored (834 Rep Dom, 892 Cuba).

**The breakdown includes the locked test half** (895 of the 1,726 unseen drawings). It
describes where the errors are; it must not be used to pick a threshold, and no drawing
for labeling may come from the locked half. Every batch below is from the mining half
only, which roughly halves the counts.

What the breakdown shows:

| | Rep Dom | Cuba |
| --- | ---: | ---: |
| Same score as Ty | 0.91 | 0.83 |
| Kappa with Ty | 0.76 | 0.61 |
| Misses: Ty gave the point, machine did not | 0.12 | 0.14 |
| False passes: Ty did not, machine did | 0.09 | 0.25 |
| Ty's 1s (one criterion met) that the machine passes | 0.22 | 0.31 |
| Ty's 0s that the machine passes | 0.02 | 0.10 |

- **False passes are Ty's 1s.** 109 of the 127 unseen false passes are drawings Ty scored 1.
- **Misses are one head, narrowly.** Of 106 unseen misses, the lowest head is
  `5_sides_right` in 54 and `center_four` in 37; 57 fail on a single head, and in about
  three quarters the lowest head is between 0.50 and 0.70.
- **The threshold is not the lever.** Agreement with Ty is flat from 0.65 to 0.70 (0.863,
  0.865) and lower on either side.

### A. Rep Dom interviewer 2

The machine's mean there is not low (0.34, Ty 0.31, interviewer 0.31, on 341 drawings).
What is low is its kappa with Ty, 0.68, against 0.80 for the interviewer, who is the most
accurate in Rep Dom. The machine misses 18% of the drawings Ty gave the point (19
drawings; lowest head `5_sides_right` in 12) and passes 29 he did not (24 of them his 1s).
Its miss rate was 0.10 in 2023 and 0.23 in 2024. Of those 48 errors, 11 are already in
training and 23 are in the locked half.

- [ ] Label the 7 misses and 7 false passes in the mining half, in a blind sheet.
- [ ] Look at the 2024 misses in the mining half and training pool for a common cause: a
      different form, camera, or framing.
- [ ] Interviewer 5 has the highest miss rate (0.29 on 103 drawings) but only 2 errors
      in the mining half, so there is nothing to label; note it and move on.

### B. Cuba false passes

Cuba's false-pass rate is nearly three times Rep Dom's and explains most of the gap
between the countries. Worst clusters: 11 (0.43, kappa 0.43), 4 (0.30), and 7 (0.50 on few
drawings). Cluster 9 is the reverse, missing 0.44 of Ty's passes, on 22 drawings.

- [ ] Label the Cuba drawings in the mining half that Ty scored 1 and the machine
      passes: 21 in all, 8 of them in clusters 4 and 11 (none in 7).
- [ ] Cluster 9 has 2 misses in the mining half; add them to the same batch.
- [ ] In clusters 7 and 11 the interviewers also disagree with Ty (kappa 0.16 and 0.07),
      so check whether those photos differ (form, lighting, crop) before blaming the model.

### C. One-criterion drawings

The model separates the poles well and the middle badly, as in every earlier test.

- [ ] Mine Ty's 1s from the mining half only, split by which criterion fails, so both
      side-count heads and `center_four` get negatives.
- [ ] `5_sides_right` is the head behind half the misses: add right-shape positives the
      model scores between 0.50 and 0.70.

### D. Input changes (already listed above, still the best bet)

- [ ] Stop cutting to the central square; use a larger picture.
- [ ] Crop to the drawing before scoring.
- [ ] Contrast or brightness normalisation, for faint pencil.

### E. Housekeeping before any retrain

- [ ] Set aside a fresh test set first. The locked 918 have compared three checkpoints.
      Puerto Rico is the candidate (section F).
- [ ] Freeze one version of Ty's scores for the report and any paper. His newer sheets
      in Downloads add 48 Rep Dom and 81 Cuba scores; decide in advance that new scores
      go to the mining half or a fresh test set, never into the 918.
- [ ] Keep the 48 holdout drawings out of training. They are the only drawings where
      Chris's labels test the machine unseen. Revisit only if Puerto Rico takes that role.

### F. Puerto Rico as the held-out site

No Puerto Rico drawing has been used for training, tuning or picking examples. Keep it
that way: no mining, no machine scores looked at, no labeling, until the design is fixed.
It is a held-out site within the same study (new country, interviewers and participants;
same protocol, team and tablets), and should be called that.

- [ ] Fix the design first: a random sample of about 300 to 400 drawings chosen in
      advance, the metrics, and the model version (v3). Run the model once, after scoring.
- [ ] Reference score from a careful rescoring, not the interviewers' field score.
- [ ] Chris and Ty both score a random 150 to 200 blind, for a designed reliability figure.
- [ ] Ty has already scored 139 Puerto Rico drawings (`PR_in/ty_pent_scoring_in_PR.xlsx`:
      30 zeros, 29 ones, 80 twos). Decide whether they are the reference as they stand or
      are set aside; find out how they were chosen.
- [ ] Check which paper form Puerto Rico used and where its photos are.
- [ ] If Puerto Rico drawings might later be wanted for training, hold back a second
      untouched sample now.

### G. Blindness and selection records

Chris never saw Ty's score for a drawing, but four batches were built from Ty's scores
(`sheet_ones_v1`, `sheet_twos_v1`, `sheet_zeros_cu_v1`, `sheet_zeros_cu_v2`; 93 drawings,
83 of them in report section 6), so his score was known for the batch. That is fine for
training and not for a reliability figure. The batches in A to C have the same design.

- [ ] Add a column to `train_data.csv` recording how each drawing was selected (random,
      targeted by label, targeted by Ty's score, targeted by machine score).
- [ ] Either mix each new targeted batch with random drawings so its make-up is not
      known, or exclude targeted drawings from any agreement figure. Do the second for
      the existing 93.

### H. For a paper

- [ ] Downstream check: does using the machine's point in place of the interviewer's
      change cognitive totals or dementia classification?
- [ ] Confidence intervals that account for clustering by interviewer.
- [ ] Confirm whether Ty could see the interviewers' scores when he rescored, and that
      he scored before any machine scores existed.

## Task 1: Finish The `drawing_present` Gate

Status: acceptance met on 2026-10-03. With 19 reference-only pages in the pool
(`reference_no_drawing1-19`) and `no_drawing` rows oversampled 3x, the head
catches both stimulus-only holdout pages (`1720104339100.jpg` at P(drawing) 0.390,
`1691002368514.jpg` at 0.328) with all 44 `drawing` rows correct. More varied
pages remain welcome; the text below is the original task.

Collect **10-15 more reference-only pentagon pages** -- the printed stimulus with
no participant copy. Variety of setting is the active ingredient, not count: the
original 8 examples were all shot on one desk in similar light, and the model fit
them 8/8 while scoring 0/2 on unseen pages. Vary:

- surface and background (desk, clipboard, floor, bed, lap, patterned surfaces)
- lighting (daylight, lamp, shadow across the page, glare, dim)
- angle and framing (flat overhead, tilted, page filling the frame, page small)
- page orientation (include several sideways and upside-down)
- paper state (flat, curled, creased, on a stack)

Name them `reference_no_drawing<N>.jpeg` and drop them in the same source folder.
Label `drawing_present=no_drawing`, all other columns blank.

**Acceptance:** `1720104339100.jpg` drops below `P(drawing)=0.5` (currently 0.566,
down from 0.792), and `drawing_present` negative recall reaches at least 2/3 with
no loss on the 44 `drawing` rows.

## Task 2: Add Contrast Pages

Collect **5-10 pages showing the reference AND a participant copy**, photographed
in the same new settings as Task 1. Label normally, not as `no_drawing`.

Without these, the model can satisfy Task 1 by learning "unfamiliar background
implies no_drawing" rather than "no second hand-drawn pair is present". These
pages are what force the distinction.

**Acceptance:** no drop in `two_shapes` or the side-count heads after the Task 1
retrain.

## Task 3: Repair `center_four`

Status: repaired with score calibration (2026-10-04): in the final cross-validation the
head scores 83.7% against an 80.6% majority baseline and catches 36 of 55 bad crossings.

Earlier status, first cross-validation: not yet repaired. Cross-validation over 41 negatives (2026-10-03) shows
the head separates the classes (AUC 0.83) but does not beat the majority baseline
at argmax: 81.7% against 83.0%, 17 of 41 bad crossings caught. The holdout reading
below was within noise.

Holdout reading: acceptance met on 2026-10-03, on thin evidence. With `not_center_four`
rows oversampled 2x and 5 new staged negatives (`center_not_four5-9`, 41 in the
pool), the head scores 88.9% against an 86.1% majority baseline and catches 3 of
5 holdout negatives. One negative, `1685194135814.jpg`, still scores 0.87 and
passes. More negatives in varied settings, especially six-sided and sliver
crossings, are still worth collecting; the text below is the original task.

The same pathology as `drawing_present`, same cause: 205 positive versus 36
negative in the training pool. It answers `center_four` unconditionally and gets
0 of 5 holdout negatives right.

Collect **10-15 drawings whose crossing region is not a four-sided figure**,
across varied settings -- two pentagons that overlap at a point, cross to form a
triangle or a five-sided region, or barely intersect. The existing
`center_not_four1-4.jpeg` are few and appear similarly staged; treat them as
insufficient for the same reason the original blanks were.

Retrain with `center_four` negatives oversampled to roughly 15-20% of rows, the
ratio that worked for the gate.

**Acceptance:** `center_four` gain over majority becomes positive and negative
recall exceeds 0.

## Task 4: Decide Policy For Out-Of-Frame Pages

`1698342825872.jpg` is a photograph of the participant in which the page was
never in frame. It is currently labeled `no_drawing`, and no quantity of
reference pages will fix it -- there is nothing of the page to recognise.

Options, to be decided rather than left implicit:

- reject at intake with a page-detection check before scoring
- add an explicit `page_not_visible` category
- keep as `no_drawing` and accept it as a known unreachable case

Whichever is chosen, record it in the labeling rules section of the README.

## Task 5: Honest Threshold Calibration

Status: done 2026-10-03. Grouped 5-fold cross-validation gives 84.0% accuracy
(95% CI 80.1-87.7%) at a `min` threshold of `0.60`, selected identically in all
five folds, and AUC 0.866. `0.70` gives 82.9% with fewer false passes (22 against
40) and more false fails (38 against 16). The operating point is now a cost
decision between those two. See `pentagon/cross_validation_results.md`. The text
below is the original task.

The `0.70` operating point was selected on the holdout, which also selected the
checkpoint. Calibrating on the grouped validation split was tried and failed to
transfer -- it picked `0.30`, worth 59.6% on the holdout against a holdout-optimal
74.5%. Sixty-five validation drawings cannot pin a threshold.

Run **grouped k-fold cross-validation** (5 folds, every drawing held out exactly
once). It yields both a calibrated threshold and an unbiased estimate without
sacrificing training data, at roughly 5x one training run.

Required before any number leaves the team. Optional while this stays a pilot.

## Task 6: Build Probe Sets For The Rare Classes

The fixed holdout contains 3 `no_drawing` rows and 5 `not_center_four` rows. That
cannot measure whether Tasks 1 and 3 worked -- a complete fix shows up as 3 rows.

Build small dedicated probe sets, roughly 15 rows each, held out from training
and reported alongside the main holdout. Do **not** add them to
`holdout_expanded_v1.csv`; that split has already judged eight model variants and
should stay frozen.

## Task 7: Retrain Circle And Cube

Both share the engine and the same photo corpus, so both have been training on
sideways images. Their existing checkpoints remain valid -- inference reads
`exif_transpose` from checkpoint metadata and loads legacy checkpoints the way
they were trained -- but they have never seen upright pages.

Retrain both, then regenerate the held-out metrics in `circle/README.md` and
`cube/README.md`. Their heads are all orientation-invariant, so expect a smaller
effect than pentagon saw, but "expect" is doing work there.

While retraining, check both for the constant-predictor pathology using gain over
majority rather than raw accuracy. `circle/train_data.csv` has 19 `no_drawing`
rows out of 289, a similar imbalance to the one that broke the pentagon gate.

## Task 8: Commit

Nothing from 2026-08-06 is committed. The working tree also carries unrelated
cube changes that predate this work, so commit selectively rather than `git add -A`.

New files: `evaluate_pentagon_holdout.py`, `pentagon/pilot_test_orientation_results.md`.
Modified: `dinov2_cube_classifier.py` (EXIF loading, grouped splits, checkpoint
metadata), `dinov2_pentagon_classifier.py` (score rules), `pentagon/README.md`,
`pentagon/train_data.csv`, `pentagon/test_data.csv`, the workbook.

Workbook backups from this session:
`/private/tmp/pentagon_labels_before_no_drawing_append_20260806.xlsx` and
`/private/tmp/pentagon_labels_before_reference_nd_20260806.xlsx`.

## Standing Guidance

- Judge a head by **gain over its majority-class baseline**, never by raw
  accuracy. Both failures found on 2026-08-06 were invisible in the accuracy
  column and obvious in that one.
- When a class fails, check whether the examples are **diverse** before
  concluding there are too few. Eighteen similar photographs did nothing; six
  varied ones moved the head.
- Oversampling and class weighting fix a constant predictor only when there is
  something generalisable to learn. They are a multiplier on diverse data, not a
  substitute for it.
- At `n=47`, one holdout row is 2.1 points. Prefer AUC and paired bootstrap
  comparisons over threshold-selected accuracy when ranking models.
