# Circle scoring: crop, then score

Scores the CERAD circle drawing (CADAS items 72.1 copy and 79.1 recall) from the photo, on the 0–2 scale: 0 = no
circle, +1 closed, +1 circular. Built 2026-11-28/29 (Chris / Claude). In the CADAS Stata pipeline since 2026-11-30 as
`machine_circ_72_1_012` / `machine_circ_79_1_012` (decision 14).

**Main model since 2026-12-12: v1 with a not-circular cut of 0.80, locked** (next section). **LOCKED 2026-11-30 (Chris).**
Both checkpoints are final and set read-only. Any change is a new version with its own
held-out evaluation and fresh check.

| model | file | sha256 |
|---|---|---|
| CircleCrop | `checkpoints/circlecrop.pt` | `bdb49c701f44ea8a90e2b9744d2ce99e8b5465a80d0cb42bb4bb6f70b63385b7` |
| CircleScore-crop (final scorer, Chris's 274 labels) | `ckpt_circlescore_crop/final_model.pt` | `bf669321140c17e21c5aa5e599af3282bbbdc55f08a9f8b6d1095a53846877ca` |

Final outputs: `cadas_crop/scores.csv`. The checkpoints are read-only, so a retrain
must write new files.

## Main model since 2026-12-12: v1 with a not-circular cut of 0.80

**LOCKED 2026-12-12 (Chris).** The cut (0.80, `CUT` in `v1_threshold.py`) and its output are final;
`cadas_crop_v1t/scores.csv` is read-only, sha256 `de1315ab2d5896e9be8f716e4ea64ddffa85179b720e7e9d3e789b607cb2f2dc`. A change is a new version with its own
held-out check, never an edit. Next improvement, when about 30-50 more not-circular examples exist (from the triage
review list and `circ_borderline`): retrain with that class weighted and judge on not-circular recall too.

No retraining: the locked v1 scorer, but a circle is called not circular only when P(not_circular) >= 0.80
(v1 used the largest of three probabilities). Presence and closure unchanged. `v1_threshold.py` ->
`cadas_crop_v1t/scores.csv`; `export_stata_scores.py` exports it as `machine_circ_*`.

| on Chris's revised labels, 68 held-out photos (v1 test models, seeds 42 / 7) | exact | not circular caught (of 5) | circular called not circular (of 41) |
|---|---|---|---|
| v1 as trained | 87.5% | 3 / 3 | 5 / 8 |
| **v1, cut 0.80** | **94.9%** | 2 / 3 | 2 / 0 |
| v2 (retrained, collapsed) | 92.6% | 0 / 0 | 0 / 0 |
| cat-cog, lenient question | 94.1% | 4 | 3 |

- The cut was picked on these 68 photos (cuts 0.5-0.995 tried; 0.7 gives 93.4%, 0.9 already loses the not-circular
  calls), so the held-out number is slightly optimistic. A label-free check agrees: on all 5,510 CADAS closed
  circles the cut calls 6.5% not circular (v1: 18.7%), close to the 5.8% in Chris's revised labels (10 of 171).
- Of the 5 revised 1s, v1 cannot get two at any cut: one photo has no crop, and one crop holds two overlapping circles.
- Against Ty (fair photos): Cuba copy 81.3 -> 86.8%, recall 82.2 -> 89.3%; PR 75.2 -> 79.1%, 77.1 -> 80.9%; DR
  58.0 -> 50.8%, 65.9 -> 62.5%. DR drops because Ty scores circularity strictly there (decision 9).
- `circ_borderline` = 1 (in `cadas_crop_v1t/scores.csv`, not in Stata) marks the 677 photos where v1 as trained
  says not circular and the cut says circular: the band where labels were inconsistent. A review flag, not a score.
- Stata: 675 pid-item scores change across the three countries, all but 7 from 1 to 2 (7 open circles go from 0
  to 1). Previous files: `CADAS/Data/_archive/machine_circ_v1_2026-12-12/`.

## Version 2 of the scorer (2026-12-12): retrained, NOT promoted (circularity collapsed)

**What changes.** Only CircleScore-crop (the scorer) is retrained, on Chris's labels revised under one written
circularity rule. CircleCrop is unchanged. The locked v1 files above stay as they are; v2 writes to
`ckpt_circlescore_crop_v2/`.

**Why.** Validating the API-model scorer in cat-cog (`cerad_drawn_score("circle", ...)`) against Chris's labels showed
that the labels do not follow one circularity line:
- Of cat-cog's 15 misses on 54 held-out labelled circles, 13 were circularity alone, and they went both ways (7
  lenient, 6 strict).
- Side by side, near-identical drawings carry opposite labels: a mild tilted oval labelled not circular next to a
  more stretched oval labelled circular. Several labelled not circular are round apart from flat stretches or soft
  corners (the photos are listed in the local corrections file, not in this repo).
- A rough elongation measure from the ink pixels does not separate Chris's circular and not-circular labels (medians
  1.28 vs 1.30 among closed circles it could measure).

The same inconsistency caps v1: its documented weak spot is Chris's 1s, "borderline ovals Chris calls not circular"
(see How accurate it is). A model cannot learn a line the labels do not hold.

**The rule (Chris, 2026-12-12): lenient.** A circle is NOT circular only if it is clearly elongated (about 1.3:1 or
more, an oval nobody would call a circle), teardrop-shaped or pointed at one end, or angular with distinct corners.
Wobbly lines, mild ovals or eggs, flat stretches and rounded squares are circular. This writes down the line Chris
already uses in practice (decision 11) and keeps the circle item about making a closed rounded figure, not about
hand steadiness. Chris chose it over the strict alternative (any oval fails) because it matches most of his
existing labels.

**Why all labels are reviewed, not just the five first corrected.** Five labels were corrected first
(`circle/circularity_corrections_2026-12-12.csv`), but they were picked because cat-cog disagreed with them.
Correcting only those would move the answer key toward cat-cog and inflate its benchmark against v1 and v2. So every
closed or open circle labelled not circular (54) is reviewed under the rule, and every one labelled circular (129)
is skimmed for clear failures, with no model output shown:
`review/circularity_review_lenient_2026-12-12.xlsx` (keep / flip per row; the five are pre-filled as flip).
Decisions go to a corrections file; `circle/train_data.csv` and `test_data.csv` are not edited.

**Review result (Chris, 2026-12-12).** Of the 54 labelled not circular, 13 stay not circular (teardrops, pointed
eggs, scribbles, angular shapes) and 41 flip to circular; none of the 129 labelled circular flip. Chris gave the
decisions in chat, so they are stored in `review/circularity_review_decisions_2026-12-12.csv` and a filled copy of
the workbook, `review/circularity_review_lenient_2026-12-12_DECIDED.xlsx` (the blank workbook is untouched). Applied
by `v2_retrain.py apply` -> `circle/circularity_corrections_v2_2026-12-12.csv` and revised label copies in `v2/`.
Closed circles labelled circular: 122 of 171 before, 161 of 171 after. 12 of the flips are in the 68 held-out photos.

**Kept apart from v1.** v2 lives on git branch `circle-v2-lenient` (v1 stays on `crop-then-score`) and in its own
files: `v2/` (labels, test models, held-out results), `ckpt_circlescore_crop_v2/`, `cadas_crop_v2/`. Nothing in
`ckpt_circlescore_crop/`, `cadas_crop/` or the label CSVs is written to.

**How v2 is judged.** Same split (the 68 held-out photos), seeds and checkpoint procedure as v1. On the revised
labels report: v1 (locked), v2, and cat-cog with the lenient question, so the move in each benchmark is visible. If v2
wins, re-score the 6,329 CADAS photos and re-export `machine_circ_*` to Stata only after Chris approves (that changes
the pipeline). Expect every benchmark to shift, including v1's 84.6%, because the answer key changes.

**Held-out results (2026-12-12).** The 68 held-out photos through the real pipeline (CircleCrop pad 0.5 -> scorer; no
crop -> 0). Test models trained without those 68, seeds 42 and 7 (`v2_retrain.py eval` -> `v2/heldout_metrics.csv`,
`v2/heldout_predictions.csv`):

| model | vs Chris's old labels | vs revised labels | within one (revised) |
|---|---|---|---|
| v1 recipe, old labels (seed 42 / 7, mean) | 85.3 / 83.8, **84.6%** | 83.8 / 88.2, **86.0%** | 100% |
| v2, revised labels (seed 42 / 7, mean) | 76.5 / 76.5, 76.5% | 92.6 / 92.6, 92.6% (= always-circular baseline) | 100% |
| cat-cog, lenient question (`claude-sonnet-5-5`, one run) | 82.4% | **94.1%** | 100% |

- **v2 is degenerate: it never scores 1.** On the held-out photos it gives every closed circle 2 (0 of 68 scored 1;
  the 5 photos whose revised score is 1 get 2 or 0). 92.6% is exactly the "every closed circle is circular" baseline.
  On all of CADAS (`v2_retrain.py score-cadas` -> `cadas_crop_v2/`) it scores 1 on 27 of 6,124 photos; v1 scored
  1,036, and v2 moves 1,010 of them to 2. Cause: after the review only 13 of 183 labelled circles are not circular
  (about 10 in the training split), too few for the circularity head to learn; it collapsed to "circular".
- **v2 is NOT promoted.** Instead v1 gets a stricter not-circular cut (below), which is the main model since
  2026-12-12.
- The held-out set cannot judge circularity under the lenient rule: 5 photos score 1. Exact agreement rewards the
  degenerate model; report the 1s separately (recall of not-circular) from now on.
- cat-cog does discriminate: on the same photos it scores 4 of the 5 ones as 1, and 3 of 41 twos as 1.
- Next: more not-circular examples under the lenient rule. They are rare (about 6% of closed circles), so find
  candidates on purpose (v1's not-circular calls, Ty's 1s, cat-cog's not-circular calls, triage review cases) and have
  Chris label them; then retrain with the not-circular class weighted, and judge on not-circular recall as well as
  exact agreement.
- Small sample: treat the held-out numbers as ±5–8 points, as for v1.

## How it works: two steps

    photo ──► 1. CircleCrop (detector) ──► crop of the drawn circle ──► 2. CircleScore-crop (scorer) ──► 0–2 score
                       │
                       └── no drawn circle found ──► score 0 (the scorer is not run)

1. **CircleCrop** (`crop_circle.py`, `checkpoints/circlecrop.pt`): finds the participant's hand-drawn circle and cuts
   it out with a margin of half the circle's size on each side (pad 0.5). It knows two classes, `drawn_circle` (the
   target) and `printed_circle` (the bold printed reference on DR/PR pages), so it never crops the reference. If
   the reference falls inside a crop, it is painted white. On Cuba's whole-sheet photos it picks the circle out of
   the four figures. It runs on the CPU.
2. **CircleScore-crop** (`ckpt_circlescore_crop/final_model.pt`): the CircleScore model (DINOv2 ViT-B/14 + LoRA,
   LP-FT recipe, `dinov2_multihead_classifier.py`) retrained on crops of Chris's 274 labelled photos. Three heads:
   presence (circle / no_circle / no_drawing), closure, circularity.

Run everything (resumable; reads `cog_merged.dta` for DR, PR and Cuba, photos from the Drive mount):

    python circle/crop/score_cadas_crop.py run       # crop + score every photo -> cadas_crop/raw.csv, cadas_crop/crops/
    python circle/crop/score_cadas_crop.py build     # merge with CADAS ids, flags -> cadas_crop/scores.csv
    python circle/crop/score_cadas_crop.py report    # agreement with Ty -> cadas_crop/agreement.csv

Output `cadas_crop/scores.csv`: one row per participant × item (8,774 rows; 6,329 photos scored). Columns:
`country, item, pid, manual_012` (Ty's cs_72_1/cs_79_1), `photo_field, stem, cropped, crop_score`, the three heads'
probabilities and predictions, `machine_012`, the flags `in_scorer_labels` (one of Chris's training photos),
`in_cropper_set` (CircleCrop annotation set), `in_claude_labels` (labelled by Claude, decision 10), and
`machine_circ_model` (model name and date).

## How accurate it is

**Against Chris** (68 of his labelled photos neither model saw in training; two training seeds; test models used
the final recipe without those 68):

| | exact | within one | weighted kappa |
|---|---|---|---|
| model vs Chris | 84.6% | 98.5% | 0.82 |

Clear 0s and 2s are almost always right (seed 42: 0 in 22/23, 2 in 27/30). The weak spot is Chris's 1s (9/15): five of the
misses are scored 2, i.e. borderline ovals Chris calls not circular.

**Three ways, same photos** (the 48 of those 68 that Ty also scored):

| | exact | within one | weighted kappa |
|---|---|---|---|
| Chris vs Ty | 65% | 96% | 0.48 |
| model vs Ty | 58–60% | 96% | 0.40–0.43 |

On all 191 photos both Chris and Ty scored, they agree 62% (Cuba 72%, DR 55%), and Ty is the stricter rater:

| Chris \ Ty | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 14 | 4 | 1 |
| 1 | 16 | 27 | 11 |
| 2 | 8 | 33 | 77 |

**Against Ty on all of CADAS** (photos never labelled or annotated; `score_cadas_crop.py report`):

| | copy 72.1 | recall 79.1 | within one |
|---|---|---|---|
| Cuba (whole sheets, first time scored) | 81.3% | 82.2% | 94–95% |
| DR | 58.0% | 65.9% | ~98% |
| PR | 75.2% | 77.1% | 96–99% |

On the same DR/PR photos the old whole-photo CircleScore v2.0 got 57–74%. The model follows Chris's standard, so
its gap with Ty is mostly the Chris–Ty gap (decision 9). Small samples: treat the held-out numbers as ±5–8 points.

## Decisions

Each line: what was decided, why, and where it lives.

1. **Two steps, crop then score.** CircleScore v2.0 agreed with Ty only 57–74% on CADAS photos, because many photos
   hold more than the participant's circle (printed reference, whole sheets with four figures, hands, clipboards).
   Head-to-head (same recipe, same 206 training photos, 68 held out): whole photo 80.9% exact vs Chris, crop then
   score 85.3%; no-circle photos scored 0: 21/22 vs 22/22. A 3-photo difference, so suggestive, but cropping costs
   nothing and is the only way to score Cuba's whole sheets. (Step B section below, `crop_vs_whole.py`.)
2. **Detector = torchvision Faster R-CNN** (MobileNetV3-Large FPN, COCO weights), not YOLO as first planned: it needs
   nothing extra installed. **CPU only**: on Apple MPS torchvision detection gives NaN losses.
3. **Boxes bootstrapped, then checked by eye.** OWLv2 zero-shot proposed candidate boxes. Every one of the 474 images
   was checked on overlay sheets, unclear ones on gridded close-ups (`decisions_pass1.txt`, `build_boxes.py`).
   Annotation set = all of Chris's labelled circle images + 200 full-sheet photos (Cuba `_4`, DR/PR participants
   with no circle photo). Chris's old test split is not a holdout (55 of its 57 images are also in train), so a new
   stratified holdout was drawn (134 images).
4. **The printed reference circle is its own class** and is painted white inside crops, so neither model can
   mistake it for the participant's circle. Result: reference cropped 0 times (held out and 192 fresh photos).
5. **Checkpoint epoch 12, threshold 0.5.** Chosen on the held-out set, so those numbers are slightly optimistic.
   The independent test is the 192 fresh photos used for nothing else: 184/187 circles cropped correctly, 0 wrong
   crops.
6. **No contrast enhancement.** More contrast made the cropper worse (drawn circles found 84 → 83 mild stretch, 81
   CLAHE clip 2, 80 CLAHE clip 4; reference cropped 0 → 1–2). Line darkness is how it tells the bold printed
   reference from a thin pen line. Faint drawings, if they become a problem, need more faint training boxes, not
   altered photos.
7. **No crop → score 0.** A photo where the cropper finds no drawn circle is scored 0 without running the scorer.
   Misses track drawing quality (Chris's point). Of the 3 fresh-photo misses, 2 are drawings that would score low
   anyway (a tiny '0', an irregular blob; the third is cut off by the photo edge). 85 of 5,634 photos Ty scored 1
   or 2 got no crop (1.5%).
8. **Scorer retrained on crops at pad 0.5, on all of Chris's 274 labels.** The scorer sees crops exactly as the
   cropper makes them. `SCORE_PAD = 2.0` in `crop_circle.py` is only for feeding the old whole-page v2.0 model and
   is not used by the final pipeline.
9. **Chris's labels are the standard, not Ty's.** The model is trained on Chris's labels only. Chris and Ty
   disagree mostly on circularity (Chris 2 / Ty 1 in 33 of 191 shared photos), and that disagreement caps
   agreement with Ty. Open question: train to Ty's standard, or between the two? Retraining is quick once decided.
10. **Claude's extra labels are kept but not trained on.** Claude labelled 236 crops by eye (`active_labels.py`,
    `active/my_labels.csv`), picked by model uncertainty (120), predictions 2 points from Ty (60) and at random
    (60). At Chris's request every row is flagged `labeled_by="Claude"` with `labeled_on` and `why_picked`.
    `scores.csv` flags those photos in `in_claude_labels`. Adding them to Chris's labels scored worse on Chris's
    held-out photos (80.9% vs 84.6%, two seeds each; `claude_labels_test.py`), so the final model uses Chris's only.
11. **Circularity line = Chris's actual (lenient) line, not "the stricter rule".** Chris asked Claude to use his
    stricter rule, after a first 40-crop blind check suggested he was stricter. Two further blind checks showed the
    opposite: Chris calls about 3 in 4 closed circles circular, ovals and notches included. Labelling strictly,
    Claude matched him 37.5%; with a lenient line, 88% (not circular only if clearly elongated, about 1.3:1 or more,
    teardrop/pointed, or angular/jagged/square-like). Closure: ends meet (a tail or overlap is fine) = closed; a
    visible gap = not closed (121/121). Claude's strict first pass is kept in `active/my_labels_strict_v1.txt`,
    not used. Chris can override.
12. **Which photo to score.** `c_<item>_1_pic` if the file exists; otherwise `c_<item>_4_pic`, but only for Cuba
    (whole sheet, both items) and DR/PR recall (one page with the four figures). The DR/PR copy `_4` photo is the
    cube page alone, never a circle (scoring it gave 14.9% exact), so those participants have no circle photo.
13. **Photos come from the Drive mount; stalls go through rclone, never by restarting Drive.** The mount stalled
    mid-read on some Cuba photos (process at 0% CPU). Fix: stop our own process, fetch the missing files with
    `rclone copy "cadas-drive:Cuba/All_Image_Files" ~/cadas_sync_staging/circle_cu --drive-root-folder-id
    1W2cJLOLxbqzOAwJhLhGSqwAfzOjg0nTo --files-from <list>`, resume (`API_STAGED` in `score_cadas_crop.py`).
    Coverage was checked against the Drive API: every usable photo is scored. PR has about 766 photo names with no
    file on Drive at all (never uploaded).
14. **In the CADAS Stata pipeline** as `machine_circ_72_1_012` / `machine_circ_79_1_012`, mirroring `machine_pent_score`
    (does not feed cs_72_1/cs_79_1 or any total). Wired in 2026-11-30: `export_stata_scores.py` writes one row per pid to
    `CADAS/Data/{DR,CUBA,PR}_in/machine_{pent,circ}_score_{DR,CU,PR}.csv`; `Read/Cog_Scoring_Read.do` merges them by pid
    for all three countries (comparison columns, supplement only, dropped from the public release). A pid whose
    duplicate records hold photos that score differently is left missing. Rules: `CADAS/docs/machine_pent_score.md`.

## Open items

- Whose circularity standard to train to (decision 9). Chris's lenient rule written down 2026-12-12; scorer v2
  retrain waits on the label review (see "Version 2 of the scorer" above).
- Where the model and Ty differ by 2 points, Claude's eye sided with Ty in only 2 of 60; many are Cuba copy sheets
  Ty scored 0 with a clear circle drawn. Worth asking Ty how 0 was entered there.
- Pipeline wiring (decision 14).
- Step C: the same crop-then-score setup for pentagons (PentagonScore still scores the whole photo).
- Disk: `~/cadas_sync_staging/circle_cu` (3.6 GB) and the four test models in `claude_test/` can be removed once no
  longer needed.

---

# Details

## CircleCrop data
- `images.csv`: 474 images = every image in `circle/train_data.csv` + `test_data.csv` (Chris's labels;
  55 of the 57 test images are also in train, so the old test split is not a holdout) + 200 full-sheet
  photos (Cuba copy/recall `c_72_4_pic`/`c_79_4_pic`, DR/PR participants with no circle photo). Staged
  upright (EXIF), long side 1280 (`make_candidates.py`).
- `boxes.csv`: 320 drawn + 124 printed circle boxes. Candidates from OWLv2 zero-shot; every image checked by
  eye on overlay sheets, the unclear ones on gridded close-ups (`decisions_pass1.txt` -> `build_boxes.py`).
- Held out: 134 images (25% of the labelled images, 1/3 of the full-sheet sample, stratified), never trained on.

## CircleCrop results (checkpoint `checkpoints/circlecrop.pt`, epoch 12, threshold 0.5)
Held out (134): drawn circle found 84/86 (97.7%, IoU >= 0.5, mean IoU 0.91); printed reference picked 0;
false crop on images with no drawn circle 0/48. Labelled set 45/46, full-sheet 39/40; CU 50/51, DR 31/32, PR 3/3.
The checkpoint was chosen on the held-out set, so these are slightly optimistic -> the production check below
is the independent test.

Production check (`production_check.py`, 192 fresh CADAS photos never annotated: 48 each DR circle, PR circle,
Cuba copy sheet, Cuba recall sheet): 184 crops, **every one verified correct by eye**; 8 no-crops = 5 with no
circle to crop + 3 misses (a tiny '0', an irregular blob, a circle cut off by the photo edge). See `review.csv`.
Unbiased estimate: drawn circle cropped correctly in 184 of 187 photos that had one (98.4%), 0 wrong crops, 0
crops on the 5 photos with no circle.

Misses vs drawing quality (Chris's point): the labelled held-out miss is not_closed/not_circular
(base rate 35%); 2 of the 3 production misses are drawings that would score low anyway.

Misses, looked at closely (`eval/misses_zoom.jpg`):
- 1681306263297 (CU, Chris: circle / not_closed): the only shape near the circle's spot is four-sided; no
  recognisable circle on the page -> no crop is defensible (participant failure, as Chris predicted).
- 1697751750845 (DR, two pages in one photo): the participant drew two rounded attempts; the cropper took the
  lower one, the verified box is the upper arch. Both are attempts at the circle.

## Feeding crops to the old whole-page CircleScore v2.0 (superseded by decision 8)
CircleScore v2.0 was trained on whole pages, so how much page the crop keeps matters (held-out labelled circles,
n=45, vs Chris's 0-2 label): pad 0.15 -> 27% exact; 0.5 -> 27%; 1.0 -> 53%; **2.0 -> 71% exact, 100% within one**;
3.0 / 4.0 -> 67%. `SCORE_PAD = 2.0` comes from this test. These 45 images were in v2.0's own training set as whole
photos, so this showed the crop keeps what the scorer needs, not real accuracy. It led to retraining on crops.

## Step B check: scoring the crops vs scoring the whole photo (`crop_vs_whole.py`, stepB/)
Two CircleScore models, same DINOv2 LP-FT recipe and seed, trained on the same 206 labelled images (CircleCrop's
training split): one on circle crops (pad 0.5), one on whole photos. Tested on the 68 held-out labelled images
neither saw; the crop model gets the real pipeline (CircleCrop output; no crop -> 0).

| | exact 0-2 vs Chris | within one | circles only, exact | no-circle images scored 0 |
|---|---|---|---|---|
| whole photo | 80.9% (55/68) | 97.1% | 73.9% (34/46) | 21/22 |
| **crop pipeline** | **85.3% (58/68)** | **98.5%** | **78.3% (36/46)** | **22/22** |

Small sample (a 3-image difference), but cropping costs nothing and helps a little. The 10 crop-model
disagreements (stepB/crop_model_errors.jpg): 9 crops are the drawn circle, and the errors are circular/not_circular
judgement calls (and one double loop); the 10th is the Cuba page with no recognisable circle. None is a cropping error.
The production scorer is `ckpt_circlescore_crop/final_model.pt`, the same recipe retrained on all 274 labels.

## Claude's labelling and the circularity calibration
- `calib/`: blind contact sheets of Chris's labelled crops (`blind_key.csv`, `blind2_key.csv`, `blind3_key.csv`)
  used to calibrate Claude's eye before labelling (decision 11).
- `active/pick.csv` (what was picked and why), `active/sheet_NN.jpg` (numbered contact sheets, shuffled so the
  label is blind to the reason and the prediction), `active/my_labels.txt` (codes: C2 closed+circular, C1
  closed+not circular, O1 open+circular, O0 open+not circular, N no circle, D no drawing, X skipped),
  `active/lenient_flips.txt` (59 labels changed from the strict to the lenient pass).
  Final 236 labels: circle 232, no_circle 3, no_drawing 1.
- `claude_test/`: the test of decision 10 (labels_chris.csv 206, labels_chris_claude.csv 442; models chris_s42 0.853,
  chris_s7 0.838, chris_claude_s42 0.824, chris_claude_s7 0.794 exact on the 68 held out).

## Use
    python circle/crop/crop_circle.py IMAGE_OR_DIR OUT_DIR       # crops + crops.csv
    python circle/crop/train_detector.py --epochs 20              # CPU (MPS gives NaN in torchvision detection)
    python circle/crop/evaluate.py                                # held-out metrics + eval/sheet_NN.jpg
    python circle/crop/production_check.py                        # fresh-photo contact sheets
    python circle/crop/score_cadas_crop.py run | build | report   # full CADAS scoring (top of this file)
    python circle/crop/active_labels.py select | apply            # Claude's labelling
    python circle/crop/claude_labels_test.py prepare | train <chris|chris_claude> <seed> | eval
