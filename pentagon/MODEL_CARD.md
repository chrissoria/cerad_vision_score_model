---
library_name: transformers
base_model: facebook/dinov2-base
pipeline_tag: image-classification
tags:
  - dinov2
  - cognitive-assessment
  - drawing-scoring
  - pentagon-copy
---

# PentagonScore v3.0

PentagonScore scores photographs of the overlapping-pentagons copy item used in
cognitive assessment. It returns a 0/1 score per drawing, the two criteria the score
is built from, and a pass probability for ranking drawings for human review.

It is a first-pass scorer: about as reliable as interviewers' field scores and a few
points short of a careful second look. It is not a diagnostic tool.

## Scoring rule

One point if the participant draws (a) two five-sided figures that overlap, and (b)
the crossing creates a four-sided figure. There is no partial credit.

> Un punto si el sujeto dibuja: (a) dos pentágonos (figuras con 5 lados) superpuestos,
> Y (b) el punto de cruce crea una figura de 4 lados.

## How to use

```bash
pip install "cat-cog[vision]"
```

```python
from catcog import pentagon_score

results = pentagon_score("./pentagon_photos/")
print(results[["image_file", "score", "criterion_a", "criterion_b", "pass_probability"]])
```

`pentagon_score` downloads `model.safetensors` and `config.json` from this
repository and runs the model locally. No picture leaves the machine and no API key
is needed.

| Output column | Values | Meaning |
| --- | --- | --- |
| `score` | 0/1 | 1 only when both criteria are met |
| `criterion_a` | 0/1 | two shapes, overlapping, both five-sided |
| `criterion_b` | 0/1 | the shapes overlap and the crossing is four-sided |
| `pass_probability` | 0-1 | product of the six head probabilities; use it to order a review queue |
| `<check>_point` | 0/1 | the five finer checks: `two_shapes`, `overlapping`, `center_four`, `5_sides_left`, `5_sides_right` |

## Model

A DINOv2 ViT-B/14 backbone (`facebook/dinov2-base`) with six independent two-class
heads: `drawing_present`, `two_shapes`, `overlapping`, `center_four`, `5_sides_left`
and `5_sides_right`. It was trained by linear probing followed by LoRA fine-tuning;
the LoRA adapters are merged into the backbone in this release, so the weights load
with plain `transformers`.

A check is met when its head scores at least `0.70` and the checks it depends on
were met: nothing without a drawing, nothing else without two shapes, no crossing
without an overlap. The `center_four` score is first corrected for the oversampling
of its negative class in training (`score_calibration` in `config.json`).

Photos are turned upright using their EXIF orientation, resized so the short side is
255 pixels, and cropped to the central 224 x 224 square.

## Training data

524 drawings: photographs of participants' pages from a population study of older
adults in the Dominican Republic and Cuba, plus a small number of pages staged to
cover rare cases (pages with no drawing, crossings that are not four-sided). Each
drawing was labeled on the six checks by one rater, counting sides literally and
giving the benefit of the doubt on marks from a shaky hand. Each drawing was used in
six orientations. No participant images or labels are distributed with this model.

## Evaluation

The test set is 918 participant drawings that no version of the model was trained
on, tuned on, or selected against. The reference is a separate human rescoring of
the photographs.

| | Drawings | Agreement with the human rescoring |
| --- | ---: | ---: |
| All | 918 | 83.6% (95% CI 81-86%) |
| Dominican Republic | 430 | 89.3% |
| Cuba | 488 | 78.5% |
| Interviewers' field scores, same drawings | 877 | 83.6% |

Sensitivity 84.5%, specificity 82.8%, AUC of `pass_probability` 0.911. The model
passes 48.4% of the test drawings; the human rescoring passes 46.3%. Three versions of
the model have been compared on this test set.

Against the labels used for training, grouped 5-fold cross-validation of the same
recipe on an earlier 401-drawing pool gave 84.8% (95% CI 81-88%).

## Limitations

- About one drawing in six is scored differently from a careful human. Use single
  scores with caution and review borderline drawings.
- Drawings that meet only one of the two criteria are still passed about 33% of the
  time, mostly when one shape is not five-sided.
- Accuracy is about ten points lower on the Cuba pages, which use a different form.
- The model sees only the central square of each photo at 224 pixels. A small
  drawing, or one near the edge of the frame, may be missed.
- It scores the page as a whole. A page with a failed first attempt and a good second
  attempt is scored as a fail, although the test's rule is to score the best drawing.
- It cannot tell that a participant refused or was unable to draw. Score only
  drawings that were attempted, and take those codes from the interviewer's record.
- It has not been evaluated outside the two sites, on other age groups, or on
  scanned (not photographed) pages.

## Files

- `model.safetensors`: merged backbone (`backbone.*`) and heads (`heads.<name>.weight`, `.bias`)
- `config.json`: backbone configuration, head categories, preprocessing, threshold and calibration
