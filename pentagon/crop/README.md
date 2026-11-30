# PentagonCrop

Finds the participant's overlapping-pentagons drawing in a CADAS photo and crops it, so a scorer only sees that
drawing. Built 2026-11-29 (Chris / Claude) with the same method as [CircleCrop](../../circle/crop/README.md); the
shared method is written down in [CROP_METHOD.md](../../CROP_METHOD.md). Detector: torchvision Faster R-CNN
(MobileNetV3-Large FPN, COCO weights), two classes: `drawn_pentagons` (the crop target: one box around the
participant's whole copy, both shapes) and `printed_pentagons` (the printed reference figure on DR/PR forms, learned
so it is never cropped; the part of it that falls inside a crop, outside the drawing's own box, is painted white).

## The pipeline: two steps
    photo -> PentagonCrop (checkpoints/pentagoncrop.pt) -> crop (pad 0.5, printed figure painted white)
          -> PentagonScore-crop (stepB/ckpt_final/final_model.pt; v3 rule: min 0.70, center_four calibration 2.0)
          -> machine_pass (0/1) and machine_012 (one point for two five-sided shapes, one for a four-sided crossing)
    no drawing found -> 0

    python pentagon/crop/score_cadas_crop.py            # every CADAS pentagon photo -> cadas_crop/scores.csv
    python pentagon/crop/score_cadas_crop.py report     # agreement with cs_32 and Ty's rescoring sheet

`cadas_crop/scores.csv`: one row per participant (country, pid, pent_pic stem), `photo` (ok / missing_file /
no_photo), `cropped`, `crop_score`, `machine_pass`, `machine_012`, `pass_probability`, each head's `*_pred`, the
manual `cs_32` and Ty's `ty_sheet_012` (+ `sheet_half`), and the flags `in_scorer_labels` / `in_cropper_set` (drop
both for a fair comparison).

## Results (2026-11-29)
**LOCKED 2026-11-30 (Chris).** The models below are final and set read-only; any change is a new version with
its own held-out evaluation and fresh check, never an overwrite.

| model | file | sha256 |
|---|---|---|
| PentagonCrop (pass-3 detector, epoch 14) | `checkpoints/pentagoncrop.pt` (= `pentagoncrop_pass3.pt`) | `8c5eaf9944f738380482c2d2d67ec9a26934c6ddcf1c0d456af7e994cbdf7808` |
| PentagonScore-crop (final scorer) | `stepB/ckpt_final/final_model.pt` | `c8f6aa621799fd202ce7546746b049bc88de07f0fd74804a53016e7e6f6c7676` |

Crop rule: `crop_pentagon(thr=0.5, mask_printed=True, refine=True, spread=False)`, pad 0.5 for scoring (0.15 in the
cropper's own CLI and the fresh checks); scorer operating rule as v3 (min rule 0.70, center_four 2.0). Final outputs:
`cadas_crop/scores.csv`. Because the checkpoint is read-only, `train_detector.py` cannot overwrite it; a retrain
must write a new file.

**Status (2026-11-30): pass 3 is the final cropper.** Under the strict reading of the criteria check 3 has 1 wrong
crop, so a fourth pass was tried (decision 6e). Chris set the rule before it finished: pass 4 replaces pass 3 only if
it is not worse (held out >= 152/152 with 0 printed and 0 false; fresh check 4 >= 98.4% with at most 1 wrong). Pass 4
held out 150/152: two PR drawings that pass 3 finds got no crop (1738935061516: its drawn box sat on the printed
figure and was dropped; 1761147788688: drawn score 0.35, below 0.5; pass 3 scores them 0.98 and 0.80). It is worse,
so pass 3 stays (`checkpoints/pentagoncrop.pt` = `pentagoncrop_pass3.pt`; pass 4 kept as
`pentagoncrop_pass4.pt`), and fresh check 4 was not run, since it could not change the decision.
`cadas_crop/scores.csv` and the tables below are from the pass-3 cropper.

**Accepted cropper (pass-3 detector, `checkpoints/pentagoncrop_pass3.pt`, epoch 14 of 20):**

| check | drawing found / right | printed cropped | wrong crop | circle bar |
|---|---|---|---|---|
| held out (168 never trained on; `eval/`) | 152/152 (100%; CU 61, DR 65, PR 26), mean IoU 0.94 | 0 | 0/16 no-drawing pages | 97.7%, 0, 0 |
| fresh check 3 (192 never looked at; `production3/`) | 192/192 right (CU 64, DR 64, PR 64), 0 misses | 0 | 0 | 98.4%, 0 wrong |

Fresh check 3 is the unbiased estimate. The crop rule and pass criteria were frozen before its photos were drawn
(seed 20261202, `production_check3.py`), and it excludes every photo looked at before: all three annotation passes
and fresh checks 1 and 2. Every crop was judged by eye, with close-ups of the actual padded crop for 10 doubtful tiles
(`production3/review.csv`). One is borderline and counted right: Cuba 1740144965166, where both shapes are whole but
the lower tail (about 5%) of one long overshooting straight stroke runs past the crop edge. If it is counted wrong,
the check reads 191/192 (99.5%) with 1 wrong crop. Chris ruled it right on 2026-11-29: the shapes the
scorer judges are whole, and the scoring crop (pad 0.5) holds the whole stroke. The cropper is accepted. Copies spread over the page (several shapes in different places,
the failure type of check 2) were cropped whole in all 3 of them (CU 1698158019240, PR 1742663984148, PR
1759243444752).

Caveat: annotation passes 2 and 3 took about 200 hard pages out of the 3,419-photo pool: missed attempts,
spread-out copies, and false detections. The check-3 sample therefore holds fewer such pages than a random draw from
the full pool would have. The held-out set was untouched by that mining.

How the cropper got there (each pass: mine, annotate by eye, retrain, then a new fresh check with a new seed):

| version | held out | fresh check | what the check found |
|---|---|---|---|
| pass 1 (652 images) | 150/152 (98.7%), 0, 0 | check 1 (191, `production/`): 188 right, 1 miss, 2 wrong | a diamond-item page; a photo through a plastic sleeve |
| pass 2 (+152) | 152/152, 0, 0 | check 2 (192, `production2/`): 190 right, 0 miss, 2 wrong | two copies spread over the page, cropped in part |
| pass 3 (+50) | 152/152, 0, 0 | check 3 (192, `production3/`): 192 right, 0, 0 (strict: 191, 1 wrong) | a stroke tail past the crop edge (borderline) |
| pass 4 (+7) | 150/152 (98.7%), 0, 0 | not run (worse than pass 3 on held out) | two PR drawings left uncropped; rejected |

Checks 1-3 were used for development (their failures became training images), so they are no longer
independent tests.

**Contrast (`contrast_check.py`):** none 150/152, stretch 151, CLAHE 2 and 4 149; no printed picks or false crops in
any. A one-image difference is noise: no enhancement, as for the circle.

**Step B, crop vs whole photo (`crop_vs_whole.py`):** two scorers, v3 recipe, seed 42, same 430 training images.
| test | model | 0/1 agree | 0-2 exact | wkappa |
|---|---|---|---|---|
| held-out labelled (141) | whole | 82.3% | 71.6% | 0.66 |
| | crop | 87.9% | 78.7% | 0.75 |
| Ty's sheet, locked half (918) | whole | 84.3% | 75.3% | 0.69 |
| | crop | 87.1% | 80.5% | 0.77 |
Crop minus whole on the locked half: 0/1 +2.8 pts (95% CI +0.5 to +5.2), 0-2 exact +5.2 (+2.4 to +8.1). The gain is
Cuba (exact 72.5 -> 79.5); DR 78.4 -> 81.6. (PentagonScore v3, same locked half: 83.6% / 75.7%.)

**Final pipeline on every CADAS photo, re-scored with the final cropper (3,419 photos; fair rows only, i.e. never
labelled or annotated in any pass; fewer than before because passes 2-3 annotated about 200 more photos):**
| reference | country | n | crop pipeline | v3 (whole photo), same rows |
|---|---|---|---|---|
| Ty's sheet, locked half, 0/1 | all | 868 | 87.0% | 83.2% |
| Ty's sheet, locked half, 0-2 exact | all | 868 | 78.7% (wkappa 0.75) | 75.3% (0.69) |
| | Cuba | 462 | 80.1% (0.67) | 72.5% (0.53) |
| | DR | 406 | 77.1% (0.73) | 78.6% (0.74) |
| Ty's sheet, both halves, 0-2 exact | all | 1,653 | 80.5% | 78.8% |
| cs_32 (0/1) | Cuba | 1,028 | 85.3% (kappa 0.65) | 81.3% (0.57) |
| | DR | 1,099 | 88.7% (0.71) | 89.0% (0.72) |
| | PR | 583 | 80.3% (0.60) | not scored by v3 |
Cuba gains about 8 points; DR is unchanged (within a point either way). PR passes more drawings than its field
scoring (62% vs 53%); PR was never labelled, so its scoring has not been checked against a careful rater. Ty's sheet vs
pipeline (both halves, fair):
| Ty \ model | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 415 | 58 | 8 |
| 1 | 74 | 201 | 111 |
| 2 | 12 | 60 | 714 |
Cropped: Cuba 97.7%, DR 96.5%, PR 98.1% of photos (the rest have no drawing found -> 0). Against the pass-1 cropper's
run (kept in `cadas_crop_pass1/`), the final cropper changed whether a photo is cropped for 29 photos and the 0-2
score for 190 of 3,419. The scorer (`stepB/ckpt_final`) was not retrained: it was trained on crops of the labelled
images, which the final cropper finds the same way (held out 152/152). Step B (`crop_vs_whole.py`) figures above are
from the pass-1 crops.

## Decisions
1. **Same method as the circle** ([CROP_METHOD.md](../../CROP_METHOD.md)): OWLv2 candidates, every image checked
   by eye, two-class Faster R-CNN on CPU, held-out + fresh-photo checks by eye, contrast check, step B, final scorer.
2. **One drawn box around the whole copy** (both pentagons and any repeat attempt), not one box per pentagon: the
   scorer judges the pair (overlap, the four-sided crossing).
3. **A printed class**, so the printed reference on DR/PR forms is learned and never cropped; inside a crop it is
   painted white outside the drawing's own box.
4. **No-drawing pages are training negatives** (72: blank and printed-only pages, CERAD figure sheets and circle-item
   pages saved in the pentagon field); a drawn circle is not a pentagon attempt.
5. **PR annotated without labels** (80 photos): PR was never labelled for PentagonScore but its forms differ (rotated
   pages, clipboards), so the cropper needed to see them.
6. **Crop rule refined after the first checks** (`crop_pentagon(refine=True)`, the default): (a) a printed detection
   on the same spot as a higher-scoring drawn one (IoU >= 0.5) is the same figure labelled twice, so it is dropped;
   (b) the chosen drawn box grows to the confident drawn boxes that touch it (a copy is sometimes boxed in parts).
   On the held-out set this changed one image (a rotated PR page, now found: 98.0% -> 98.7%); on the fresh photos
   it fixed 3 (a Cuba copy boxed in halves, a PR drawing labelled printed, a PR page with two shapes) and changed
   no right crop. `refine=False` gives the original rule.
6b. **Annotation pass 2** (`make_pass2.py`, `decisions_pass2.txt`; 152 images, training only), mined from photos
   never looked at: DR/PR photos with no printed figure found, Cuba photos with a "printed" detection (stimulus cards,
   or a drawing labelled printed), DR/PR photos the cropper declined (missed small attempts), check 1's two wrong
   crops, and 60 photos of other test items as negatives.
6c. **Annotation pass 3** (`detect_all.py` -> `mine/detections_all.csv`, `mine_spread.py`, `make_pass3.py`,
   `decisions_pass3.txt`; 50 images, training only), aimed at check 2's failure, a copy spread over the page. The
   cropper's raw detections on all 3,419 photos were mined for: pages where a union of every confident drawn box
   differs from the chosen box; weaker drawn detections apart from the chosen box; unseen photos with no crop; and
   check 2's two wrong crops. 16 were excluded (`X`): 12 photos taken while the participant was still drawing, and 4
   unclear ones. `images.csv` now holds 854 images (809 boxed after exclusions; 640 drawn and 402 printed boxes).
6d. **Rejected: the "spread" rule** (`crop_pentagon(spread=True)`, a box around every confident drawn detection).
   It would have fixed check 2's two wrong crops, but on unseen pages it took in sentence text, the CI field and
   other items' drawings. It was rejected before any test, and the rule stayed frozen; the fix went into the
   training data instead.
6e. **Annotation pass 4** (`mine_tail.py` -> `mine/tail_candidates.csv`, `tail_sheets.py` -> `mine/tailz_NN.jpg`,
   `make_pass4.py`, `decisions_pass4.txt`; 7 images, training only), aimed at check 3's borderline crop: the pass-3
   cropper was run on the 2,166 photos never looked at, and crops whose edge is crossed by ink were ranked. All 295
   with 1-3 crossings and the 17 DR/PR pages with more were reviewed on zoomed sheets. 6 cut part of the copy (a
   stroke tail, a stray mark, or a whole extra shape below the pair), so about 0.3% of photos. Those 6 plus check 3's
   borderline photo were boxed to take in every mark. Interviewer "x" marks beside Cuba drawings are not copy marks.
   Fresh check 4 uses STRICT criteria fixed before its photos were drawn: any mark of the copy cut by the crop is a
   wrong crop. Result: the pass-4 detector held out 150/152 (two PR misses), worse than pass 3, so by the rule set
   beforehand it was rejected and pass 3 stays; check 4 was not drawn. The 7 pass-4 annotations stay in the training
   files (holdout 0) for any later retrain.
7. **Threshold 0.5, pad 0.5 for scoring** (as the circle); the cropper's own CLI pads 0.15.
8. **No contrast enhancement** (step 7).
9. **Scorer = PentagonScore v3 recipe on crops**, operating rule unchanged (min rule 0.70, center_four 2.0), so
   the only change from v3 is the input. Final scorer trained on crops of all 571 labelled images.
10. **Photos the Drive mount could not serve** were fetched with rclone (`~/cadas_sync_staging/pentagon*`, about
    0.7 GB). 451 PR photos named in the data are not in PR `All_Image_Files` on Drive (neither the mount nor the API
    lists them), and 98 Cuba photos are missing the same way; they are `missing_file` in scores.csv.

## Open items
- PR scoring has no careful reference: a sample of PR crops scored by Ty (or Chris) would tell whether the 61% pass
  rate is right.
- The 451 PR and 98 Cuba photos not on Drive.
- Wrong-item photos (another figure saved in the pentagon field): pass 2 added 60 other-item pages as negatives, and
  check 3 met none.
- PR machine scores now reach the Stata supplement (and `cs_32_machine_imputed`) without a validation sample.

## Stata pipeline
Wired into the CADAS Stata pipeline 2026-11-30: `export_stata_scores.py` writes one row per pid to
`CADAS/Data/{DR,CUBA,PR}_in/machine_{pent,circ}_score_{DR,CU,PR}.csv`; `Read/Cog_Scoring_Read.do` merges them by pid
for all three countries (comparison columns, supplement only, dropped from the public release). A pid whose
duplicate records hold photos that score differently is left missing. Rules: `CADAS/docs/machine_pent_score.md`. `machine_pent_012` / `machine_pent_score` now carry
this model in place of v3 (v3 files: `CADAS/Data/_archive/machine_pent_v3_2026-11-30/`).

## Data
- `images.csv`: 652 images. Every labelled pentagon image whose file still exists (572: `pentagon/train_data.csv`,
  `test_data.csv`, `holdout_expanded_v1.csv`, the same rows as `pentagon_labels_with_dropdowns.xlsx`; Cuba 270, DR 302)
  + 80 Puerto Rico pentagon photos drawn at random (PR was never labelled for PentagonScore). Staged upright (EXIF),
  long side 1280 (`make_candidates.py`; it reuses the upright copies in `pentagon/eval/cadas_scores/images`, and
  photos the Drive mount stalled on were fetched with rclone into `~/cadas_sync_staging/pentagon`).
- `candidates.csv`: OWLv2 zero-shot boxes (queries "two overlapping pentagons", "a hand-drawn pentagon", "a pencil
  drawing of shapes", "a printed geometric figure"), up to 7 per image after NMS.
- `prelabels.csv` (`prelabel.py`): a starting guess shown on the review sheets (`review/`): the best pair of
  separate figures one above the other = printed (upper) + drawn (lower), each grown to the union of the candidates
  in its horizontal band (OWLv2 often boxes each pentagon separately). Every image was then checked by eye.
- `decisions_pass1.txt` -> `build_boxes.py` -> `boxes.csv` (579 drawn + 321 printed boxes) and
  `review_decisions.csv`. 63 unclear images were decided on gridded close-ups (`zoom.py`, `zoom/`); every box that
  was not the plain pre-pick (121) was re-checked drawn as the final box (`qa_sheets.py`, `qa/`), which caught and
  fixed 6 boxes (a union or printed box that took in the other figure, and two staged photos).
- Held out: 168 usable images (152 with a drawing, 16 without): PentagonScore's own 48-image holdout (`test_data.csv` = `holdout_expanded_v1.csv`), labelled
  training images drawn at random (stratified by country x label) to 25% of the labelled set, and 1/3 of the PR
  sample. Never trained on.

## Box rules (decided during review)
- **Drawn box = all of the participant's copy marks**, both shapes and any repeated attempt on the same page, not
  written text, numbers or other test items. Three separate single pentagons (#578) = one box around all three.
- **Printed box = the printed reference figure** (DR/PR forms print it above the drawing space; Cuba's older forms
  have none). A blank page with only the printed figure gets a printed box and no drawn box (23 such images).
- **No drawn box when there is no pentagon attempt**: blank pages and photos of another item saved in the pentagon
  field (15 Cuba CERAD figure sheets and 15 DR circle-item pages; a drawn circle is not a pentagon attempt). With the
  printed-only pages, 72 images have no drawing; they train the "no crop" answer (16 of them held out).
- **Staged far-away photos** (`far_but_perfect_*`, `far_right_side_4`, team-made PentagonScore training images): the
  small ink drawing near the top is the target; the faint larger shapes are show-through from pages underneath.
- **Dropped (1)**: a photo taken while the participant was still drawing (hand and pen over an unreadable page).

## Use
    python pentagon/crop/crop_pentagon.py IMAGE_OR_DIR OUT_DIR      # crops + crops.csv
    python pentagon/crop/train_detector.py --epochs 20               # CPU (MPS gives NaN in torchvision detection)
    python pentagon/crop/evaluate.py                                 # held-out metrics + eval/sheet_NN.jpg
    python pentagon/crop/production_check4.py                        # strict fresh-photo check 4, written for pass 4 and never run (checks 1-3: production_check.py, _check2.py, _check3.py)
    python pentagon/crop/mine_tail.py | tail_sheets.py | make_pass4.py   # pass-4 mining (crops whose edge cuts ink)
    python pentagon/crop/detect_all.py | mine_spread.py | make_pass2.py | make_pass3.py   # mining for passes 2-3
    python pentagon/crop/contrast_check.py                           # step 7
    python pentagon/crop/crop_vs_whole.py prepare | train whole | train crop | predict | eval | train final
    python pentagon/crop/make_candidates.py | prelabel.py | zoom.py IDX.. | build_boxes.py | qa_sheets.py IDX..
