# PentagonScore Final Push Plan

Date: 2026-08-05

## Goal

Do one last targeted improvement pass, rerun the fixed holdout, then freeze the pilot result for documentation.

## Outcome

Status: completed 2026-08-05

The final 370-row targeted retrain did not improve the fixed expanded holdout. The current best pilot remains the 359-row augmented checkpoint with threshold `0.70`, re-evaluated against corrected labels at 76.6% accuracy and 76.1% balanced accuracy on the clean 47-row expanded holdout.

Active checkpoint: `pentagon/checkpoints/best_pilot_359_threshold070.pt`

The 370-row run is documented as a negative robustness check in `pentagon/pilot_test_final_370_results.md`. The README now reports the expanded holdout and current best checkpoint rather than replacing it with the final retrain.

## 1. Review The Current Operating-Point Failures

Use threshold `0.70` as the review point because it is the current conservative operating rule.

Review queue:

- `pentagon/threshold_070_failure_review_queue.csv`

Current clean expanded-holdout failures at threshold `0.70`:

- 13 total errors on the clean 47-row holdout
- 7 false positives
- 6 false negatives

Failure groups:

- `center_four_fail_only`: 3 false positives
- `left_not_five_only`: 2 false positives
- `both_not_five`: 1 false positive
- `not_overlapping`: 1 false positive
- `pass_all`: 6 false negatives

Review each failure for one of three outcomes:

- label correction needed
- training example needed
- acceptable threshold tradeoff

## 2. Draw A Few More Targeted References

Prioritize examples that match the remaining threshold `0.70` errors:

- 3-5 overlapping drawings where the center looks plausible but is not a valid four-sided center.
- 3-5 left-side-not-five examples where the left shape visually resembles a pentagon but actually has four or six sides.
- 2-3 both-sides-not-five examples where both shapes look pentagon-like at a glance.
- 2-3 not-overlapping examples where shapes are close, touching, or nearly crossing but do not create true overlap.
- 3-5 true-pass examples that are ugly, far away, rotated, or oddly proportioned but still meet every rubric item.

Keep these examples training-only; do not add them to the fixed holdout.

## 3. Score 10-20 More Random Actual Drawings

Candidate queue:

- `pentagon/random_actual_scoring_candidates_20260805.csv`

This is a random sample from unlabeled source-directory images after excluding already labeled workbook filenames and obvious synthetic/manual filenames.

While scoring, skip any candidate that is clearly not a pentagon drawing page. Add 10-20 real usable pentagon drawings to the workbook.

## 4. Final Retrain And Holdout Test

After the extra references and random actual drawings are added:

- rebuild `pentagon/train_pool_excluding_holdout_expanded_v1.csv`
- train with the same pilot schedule: 5 LP epochs + 3 LoRA epochs
- evaluate on the fixed expanded holdout
- report both:
  - clean 47-row holdout excluding unresolved `1751029530638.jpg`
  - full 48-row holdout for traceability
- compare thresholds `0.60`, `0.65`, and `0.70`

## 5. Call Criteria

Call the pilot model good enough for README documentation if:

- fixed holdout remains unchanged
- train/holdout overlap is zero
- no unresolved label corrections remain except explicitly documented edge cases
- `0.70` threshold is still the best conservative rule, or the final threshold is explicitly justified
- remaining errors are reviewed and documented as either acceptable tradeoffs or future-work examples

Do not keep iterating indefinitely after this pass unless the final holdout reveals a new systematic failure mode.
