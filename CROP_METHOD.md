# Crop, then score: the method for every figure

First built for the circle (`circle/crop/`, 2026-11-28/29), now applied to the pentagons (`pentagon/crop/`). Each
figure gets its own folder with the same scripts, and the same steps in the same order. A figure's README records
its numbers and any step it did differently, with the reason.

| # | Step | Circle | Pentagons |
|---|---|---|---|
| 1 | **Annotation set**: every labelled image of the figure (its label workbook), plus a sample of photo types the labels do not cover. Staged upright (EXIF), long side 1280. | 274 labelled + 200 full sheets (Cuba `_4`, DR/PR without a circle photo) | 572 labelled (`pentagon_labels_with_dropdowns.xlsx` minus 15 images no longer on Drive) + 80 PR photos (PR was never labelled) |
| 2 | **Candidate boxes**: OWLv2 zero-shot (`make_candidates.py`), numbered overlay sheets. | | target can be the union of two boxes (one per pentagon) |
| 3 | **Check every image by eye**: two classes, the participant's drawing (crop target) and the printed reference (learned so it is never cropped). Unclear ones on gridded close-ups (`zoom.py`). Decisions file → `boxes.csv` (`build_boxes.py`), which also fixes the held-out split. | `drawn_circle`, `printed_circle`; 25% of labelled + 1/3 of full sheets held out | `drawn_pentagons` (box around the whole copy), `printed_pentagons`; PentagonScore's own 48-image holdout + labelled to 25%, + 1/3 of PR held out |
| 4 | **Detector**: torchvision Faster R-CNN, MobileNetV3-Large FPN, COCO weights, 2 classes, CPU (MPS gives NaN), SGD + warm-up + cosine, 90° rotations / flips / brightness / contrast; checkpoint chosen on held-out recall minus printed picks and false crops (`train_detector.py`). | | same, 20 epochs; crop rule refined (a printed box on the same spot as a higher-scoring drawn box is a double label; the drawn box grows to the confident drawn boxes that touch it) |
| 5 | **Held-out evaluation** (`evaluate.py`): recall at IoU ≥ 0.5, printed reference picked, false crops on pages with no drawing, misses vs drawing quality; contact sheets checked by eye. | 84/86 (97.7%), 0 printed, 0/48 false pass 1: 150/152 (98.7%), 0 printed, 0/16 false; final (pass 3): 152/152 (100%), 0 printed, 0/16 false |
| 6 | **Production check** (`production_check.py`): fresh photos never annotated, every crop checked by eye. This is the unbiased estimate. | 184/187 (98.4%), 0 wrong crops | final (pass-3 detector), check 3: 192/192 right, 0 misses, 0 wrong crops (1 borderline: a stroke tail past the crop edge). Checks 1 (188/191, 2 wrong) and 2 (190/192, 2 wrong) found the failure types that annotation passes 2-3 then trained on; each pass was followed by a new fresh check with a new seed |
| 7 | **Contrast check**: does contrast enhancement help the cropper? | No (84 → 80–83) | No (150 → 151 stretch, 149 CLAHE; noise) |
| 8 | **Crop vs whole photo** (step B): two scorers, same recipe, seed and training images, one on crops and one on whole photos; tested on the held-out labelled images through the real pipeline (no crop → 0). | crop 85.3% vs whole 80.9% exact | locked 918: crop 80.5% vs whole 75.3% exact 0–2 (+5.2, CI +2.4 to +8.1); 0/1 87.1% vs 84.3% |
| 9 | **Final scorer and full scoring**: scorer retrained on crops of all labels; every CADAS photo scored; agreement with Ty's rescoring compared with the old whole-photo model. | `cadas_crop/scores.csv`; Ty 58–82% | `pentagon/crop/cadas_crop/scores.csv`; final cropper: Ty's locked half 78.7% exact (v3 75.3%, same 868 fair rows), Cuba +8 pts, DR unchanged |
| 10 | **README with every decision** (what, why, where). | `circle/crop/README.md` | `pentagon/crop/README.md` |

Success bar for a new cropper: steps 5 and 6 at least as good as the circle's (held-out recall ≥ 97.7% with 0 printed
picks and 0 false crops; fresh photos ≥ 98.4% cropped correctly with 0 wrong crops).

When a fresh check misses the bar (learned on the pentagons): leave the crop rule frozen, mine the failure type from the detector's raw output on every photo (`detect_all.py`, `mine_spread.py`), annotate those pages by eye as a training-only pass, retrain, and judge a NEW fresh check (new seed, excluding every photo looked at before) with the same criteria written down before its sheets are seen. The failed check becomes development data. Say that mining takes hard pages out of the fresh pool.

Not part of the method: the extra labels Claude made for the circle (they did not improve the model; kept for
reference only).
