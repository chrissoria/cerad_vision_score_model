# PentagonScore Robustness Check Plan

This plan defines the checks needed before treating PentagonScore as a reliable model rather than a starter scaffold. The goal is to confirm whether the current DINOv2 LP-FT approach is sufficient, benchmark stronger candidate backbones, and identify parameter or data adjustments that materially improve scoring reliability.

## Current State

- `pentagon/train_data.csv` and `pentagon/test_data.csv` currently contain headers only.
- `pentagon/pentagon_labels_with_dropdowns.xlsx` contains 290 image rows: 145 Cuba and 145 Rep Dom.
- Only 2 workbook rows currently have any labels, and both are missing `5_sides_left` and `5_sides_right`.
- The current scoring schema uses six model heads:
  - `drawing_present`
  - `two_shapes`
  - `overlapping`
  - `center_four`
  - `5_sides_left`
  - `5_sides_right`
- The derived training score is 0-5, excluding `drawing_present`.
- The final binary score is 1 only when all five scoring criteria pass.

## Questions To Answer

1. Is the current DINOv2 ViT-B/14 backbone the best practical model for this task?
2. Does LoRA fine-tuning improve over a frozen-backbone linear probe?
3. Which training parameters are most stable for small labeled datasets?
4. Which augmentations help real-world photographs without corrupting left/right or geometric labels?
5. How much model uncertainty should trigger manual review?
6. Do results hold across country/source splits, not just random row splits?

## Phase 1: Labeling Prerequisites

Complete this before model benchmarking.

- Finish all required label columns for every workbook row.
- Reconcile ambiguous cases in a short written labeling guide.
- Add at least a pilot double-scored subset.
- Record disagreement rate by label head.
- Resolve disagreements before exporting train/test CSVs.
- Keep blank/non-drawing rules explicit:
  - `drawing_present=no_drawing`
  - all other heads set to negative classes.

Recommended minimum before first training run:

- At least 250 fully labeled images.
- At least 30 held-out test images.
- Positive and negative examples for every scoring head.
- Extra attention to rare positive/negative cases for `center_four`, `5_sides_left`, and `5_sides_right`.

## Phase 2: Data Splits

Create fixed split files before tuning.

- `pentagon/train_data.csv`
- `pentagon/val_data.csv`
- `pentagon/test_data.csv`

Preferred split:

- 70% train
- 15% validation
- 15% test

Split requirements:

- Stratify by final binary score when possible.
- Preserve source balance between Cuba and Rep Dom.
- Do not tune parameters on the test set.
- Save split seed and split logic.
- Check duplicate filenames and near-duplicate images before splitting.

Additional robustness split:

- Train mostly on one source and validate/test on the other source.
- Repeat in both directions:
  - Cuba train-heavy, Rep Dom held-out-heavy
  - Rep Dom train-heavy, Cuba held-out-heavy

## Phase 3: Baseline Model

Train the current implementation as the baseline.

Baseline command:

```bash
python dinov2_pentagon_classifier.py \
  --mode train \
  --image_dir . \
  --labels_csv ./pentagon/train_data.csv \
  --save_dir ./pentagon/checkpoints \
  --batch_size 8
```

Record:

- train/validation sample counts
- class distribution for each head
- best linear-probe epoch
- best LoRA epoch
- final held-out test metrics
- confusion matrix for each head
- per-image probability outputs

## Phase 4: Required Code Checks Before Benchmarking

These should be addressed before using the pentagon model for serious comparison.

### Disable Horizontal Flip For Pentagon

The shared cube engine currently uses horizontal flipping in training and TTA. This is unsafe for pentagon because labels include `5_sides_left` and `5_sides_right`; flipping the image swaps left/right visually while labels remain unchanged.

Pentagon training should use:

- no `RandomHorizontalFlip`
- no horizontal-flip test-time augmentation
- rotation/crop/color augmentations only if they preserve scoring semantics

### Save And Load The Best Model

The current training code saves `final_model.pt` from the last epoch. For small datasets, the last epoch may be worse than the best validation epoch.

Required changes:

- save the best LoRA checkpoint with full metadata:
  - `dimension_config`
  - `model_name`
  - `lora_r`
  - `lora_alpha`
  - transform settings
  - validation metrics
- make inference load the best checkpoint cleanly
- clearly distinguish:
  - `best_model_linear_probe.pt`
  - `best_model_lora_finetune.pt`
  - `final_model.pt`

### Add Evaluation Script

Add a held-out evaluation mode that accepts labels and predictions.

Required outputs:

- accuracy
- balanced accuracy
- precision
- recall/sensitivity
- specificity
- F1
- confusion matrix
- final binary score accuracy
- final binary score sensitivity/specificity
- low-confidence review count

## Phase 5: Backbone Benchmark

Compare DINOv2 against newer candidate backbones.

Candidate models:

- `facebook/dinov2-base`
- `facebook/dinov3-vitb16-pretrain-lvd1689m`
- `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`

Primary comparison:

- frozen backbone plus classification heads
- same train/val/test split
- same image preprocessing
- same metrics

Secondary comparison:

- LoRA fine-tuning for the best frozen-backbone candidates
- compare against frozen-only performance
- keep the model only if improvement is consistent, not just one lucky split

Decision rule:

- Use DINOv2 if DINOv3 does not materially improve validation/test metrics.
- Prefer the smaller/faster model when metrics are equivalent.
- Do not switch backbones based only on average accuracy; prioritize final binary score, balanced accuracy, and recall/specificity on the rare geometric heads.

## Phase 6: Parameter Sweep

Run a small controlled sweep after the data split is fixed.

Parameters to test:

| Parameter | Values |
| --- | --- |
| image size | `224`, `336` |
| dropout | `0.2`, `0.3`, `0.5` |
| label smoothing | `0.0`, `0.05`, `0.1` |
| LoRA rank | `4`, `8`, `16` |
| LoRA learning rate | `1e-4`, `2e-4`, `5e-4` |
| weight decay | `1e-4`, `1e-3` |

Keep the first sweep small. The likely high-value tests are:

1. DINOv2, 224, frozen only
2. DINOv2, 224, LoRA rank 8
3. DINOv2, 336, frozen only
4. DINOv3 ViT-B/16, 224, frozen only
5. DINOv3 ViT-B/16, 336, frozen only
6. Best frozen candidate plus LoRA rank 4 or 8

## Phase 7: Augmentation Checks

Safe candidate augmentations:

- slight rotation
- mild brightness/contrast jitter
- mild perspective/affine transform
- random resized crop only if the drawing remains fully visible
- grayscale normalization if color is irrelevant

Avoid or test carefully:

- horizontal flip
- vertical flip
- aggressive crop
- heavy RandAugment
- large hue changes
- transformations that remove faint pencil lines

Recommended pentagon transform starting point:

- resize with padding or conservative crop
- random rotation within a small range
- mild brightness/contrast jitter
- no horizontal flip

## Phase 8: Confidence Thresholding

Do not force all predictions into automated pass/fail use.

For each head, inspect confidence distributions and define review bands:

- high confidence pass
- high confidence fail
- manual review

Candidate initial rule:

- if max probability is below `0.70`, flag for manual review
- if final score depends on one low-confidence head, flag for manual review
- if heads are logically inconsistent, flag for manual review

Examples of logical inconsistency:

- `drawing_present=no_drawing` but scoring heads are positive
- `two_shapes=not_two_shapes` but `overlapping=overlapping`
- `overlapping=not_overlapping` but `center_four=center_four`

## Phase 9: Error Review

For every benchmark run, create an error-review CSV with:

- image
- true labels
- predicted labels
- probabilities
- final true score
- final predicted score
- error type
- reviewer note

Review errors by category:

- poor image quality
- cropped drawing
- faint lines
- multiple drawings/reference image visible
- ambiguous two-shape count
- ambiguous five-side count
- ambiguous center overlap
- likely label error

Use this review to decide whether to add data, tighten labeling rules, or adjust preprocessing.

## Phase 10: Acceptance Criteria

Do not call the pentagon model production-ready until all are met:

- scoring protocol and label schema are finalized
- test set is held out and not used for tuning
- every head has enough positive and negative examples
- double-scored pilot subset has acceptable agreement
- final binary score metrics are reported
- per-head metrics are reported
- model performance is stable across at least three seeds or folds
- source/country split does not show severe degradation
- low-confidence/manual-review policy is documented
- checkpoint metadata supports reproducible loading

Suggested minimum reporting table:

| Metric | Target |
| --- | --- |
| final binary accuracy | report |
| final binary sensitivity | report |
| final binary specificity | report |
| per-head balanced accuracy | report |
| per-head F1 | report |
| manual-review rate | report |
| source-split performance gap | report |

Set final numeric thresholds after the first fully labeled benchmark, because the difficulty and class balance are not known yet.

## Deliverables

- finalized labeling guide
- completed workbook
- fixed train/val/test CSVs
- benchmark configuration table
- evaluation script/output
- error-review CSV
- selected checkpoint
- README metrics update
- short model card documenting:
  - dataset split
  - scoring rubric
  - model backbone
  - training parameters
  - known failure modes
  - manual-review threshold

## References

- DINOv2: https://github.com/facebookresearch/dinov2
- DINOv3: https://github.com/facebookresearch/dinov3
- Hugging Face DINOv3 docs: https://huggingface.co/docs/transformers/model_doc/dinov3
- LoRA: https://arxiv.org/abs/2106.09685
- LP-FT: https://arxiv.org/abs/2202.10054
