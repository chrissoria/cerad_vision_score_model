"""
Held-out evaluation for PentagonScore checkpoints.

Runs a trained pentagon checkpoint over a labeled holdout CSV, applies both the
default argmax rule and stricter component-probability thresholds, and writes
final-score metrics, per-head component accuracy, and an error-review CSV.

Example:
    python evaluate_pentagon_holdout.py \
        --model_path ./pentagon/checkpoints/best_pilot_359_threshold070.pt \
        --labels_csv ./pentagon/holdout_expanded_v1.csv \
        --out_dir ./pentagon/eval/best_pilot_359
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch

import dinov2_cube_classifier as engine
import dinov2_pentagon_classifier as pentagon

# Positive category per scoring head. `drawing_present` gates the score but is
# not one of the five points.
POSITIVE_CATEGORY = {
    "two_shapes": "two_shapes",
    "overlapping": "overlapping",
    "center_four": "center_four",
    "5_sides_left": "five_sides",
    "5_sides_right": "five_sides",
}
SCORING_HEADS = list(POSITIVE_CATEGORY.keys())
ALL_HEADS = ["drawing_present"] + SCORING_HEADS

# Row with two_shapes=two_shapes but unresolved downstream component labels.
DEFAULT_EXCLUDE = ["1751029530638.jpg"]


def load_checkpoint(model_path: str, device: torch.device):
    """Load a checkpoint, applying LoRA when the state dict was saved with it."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    dimension_config = checkpoint.get("dimension_config", engine.DIMENSION_CONFIG)

    model = engine.DINOv2MultiHeadClassifier(
        dimension_config=dimension_config,
        dropout=0.5,
        freeze_backbone=True,
    )

    state_dict = checkpoint["model_state_dict"]
    has_lora = any("lora_" in k for k in state_dict)
    if has_lora:
        model = engine.apply_lora(
            model,
            r=checkpoint.get("lora_r", 8),
            alpha=checkpoint.get("lora_alpha", 16),
        )

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model, checkpoint


def predict_holdout(model, labels_df: pd.DataFrame, image_dir: str, device, use_tta: bool,
                    apply_exif: bool = True):
    """Run inference row by row so predictions stay aligned with label rows."""
    rows = []
    for _, row in labels_df.iterrows():
        image_path = row["image"]
        if not os.path.isabs(image_path):
            image_path = str(Path(image_dir) / image_path)

        probs = engine.predict_single(model, image_path, device, use_tta=use_tta,
                                      apply_exif=apply_exif)

        out = {"filename": row["filename"]}
        for dim, cat_probs in probs.items():
            for cat, p in cat_probs.items():
                out[f"{dim}_{cat}"] = round(p, 6)
            out[f"{dim}_pred"] = max(cat_probs, key=cat_probs.get)
        rows.append(out)

    return pd.DataFrame(rows)


def pass_probability(preds: pd.DataFrame) -> pd.Series:
    """Joint P(pass) via the chain rule over dependency-masked heads."""
    p = preds["drawing_present_drawing"].astype(float)
    for head, positive in POSITIVE_CATEGORY.items():
        p = p * preds[f"{head}_{positive}"].astype(float)
    return p


def apply_rule(preds: pd.DataFrame, threshold: float | None, rule: str = "min") -> pd.Series:
    """Final 0/1 score under the min combiner (argmax when threshold is None) or the product rule."""
    if rule == "product":
        return (pass_probability(preds) >= (0.5 if threshold is None else threshold)).astype(int)

    # The drawing gate clears the same threshold as the scoring heads.
    if threshold is None:
        passes = preds["drawing_present_pred"].eq("drawing")
    else:
        passes = preds["drawing_present_drawing"].astype(float).ge(threshold)
    for head, positive in POSITIVE_CATEGORY.items():
        if threshold is None:
            passes &= preds[f"{head}_pred"].eq(positive)
        else:
            passes &= preds[f"{head}_{positive}"].ge(threshold)
    return passes.astype(int)


def roc_auc(y_true: pd.Series, score: pd.Series) -> float:
    """Tie-aware AUC. Threshold-free, so it does not inherit threshold-selection optimism."""
    y = y_true.to_numpy()
    s = score.to_numpy(dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(list(pos) + list(neg)).rank().to_numpy()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def binary_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    n = tp + tn + fp + fn
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "n": n,
        "accuracy": (tp + tn) / n if n else float("nan"),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def component_metrics(joined: pd.DataFrame) -> pd.DataFrame:
    """Per-head accuracy over rows with a non-blank ground-truth label."""
    rows = []
    for head in ALL_HEADS:
        labeled = joined[joined[head].notna() & joined[head].ne("")]
        if labeled.empty:
            rows.append({"dimension": head, "n": 0, "accuracy": float("nan")})
            continue
        correct = (labeled[head] == labeled[f"{head}_pred"]).sum()
        rows.append({
            "dimension": head,
            "n": int(len(labeled)),
            "accuracy": float(correct) / len(labeled),
        })
    return pd.DataFrame(rows)


def true_final_score(joined: pd.DataFrame) -> pd.Series:
    """Ground-truth 0/1 score from the label columns, per the pentagon rubric."""
    if "final_score" in joined.columns and joined["final_score"].notna().all():
        return joined["final_score"].astype(int)

    passes = joined["drawing_present"].eq("drawing")
    for head, positive in POSITIVE_CATEGORY.items():
        passes &= joined[head].eq(positive)
    return passes.astype(int)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a PentagonScore checkpoint on a labeled holdout")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--image_dir", default=".")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--thresholds",
        default="0.30,0.40,0.50,0.60,0.65,0.70,0.75",
        help="Swept for both combiners. The product of six probabilities is "
             "systematically small, so it needs lower thresholds than the min rule.",
    )
    parser.add_argument("--exclude_filenames", default=",".join(DEFAULT_EXCLUDE),
                        help="Rows dropped from the headline 'clean' metrics (unresolved labels)")
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--score_calibration", default="checkpoint",
                        help="'checkpoint' (factors saved with the model, if any), 'none', "
                             "or explicit factors such as 'center_four=2.0'")
    args = parser.parse_args()

    pentagon.configure_engine()
    device = engine.get_device()
    print(f"Device: {device}")

    labels_df = pd.read_csv(args.labels_csv, dtype=str)
    print(f"Holdout rows: {len(labels_df)}")

    model, checkpoint = load_checkpoint(args.model_path, device)
    print(f"Loaded checkpoint: {args.model_path}")
    if "avg_val_acc" in checkpoint:
        print(f"  checkpoint avg_val_acc: {checkpoint['avg_val_acc']:.2f}%")

    apply_exif = bool(checkpoint.get("exif_transpose", False))
    print(f"  EXIF orientation applied at inference: {apply_exif} "
          f"({'matches training' if apply_exif else 'checkpoint predates the fix'})")
    preds = predict_holdout(model, labels_df, args.image_dir, device,
                            use_tta=not args.no_tta, apply_exif=apply_exif)
    calibration = pentagon.parse_score_calibration(args.score_calibration, checkpoint)
    print(f"  score calibration: {calibration or 'none'}")
    pentagon.apply_score_calibration(preds, calibration)
    joined = labels_df.merge(preds, on="filename", how="left")

    y_true = true_final_score(joined)
    joined["final_score_true"] = y_true

    excluded = [f for f in args.exclude_filenames.split(",") if f]
    clean = joined[~joined["filename"].isin(excluded)].reset_index(drop=True)

    for frame in (joined, clean):
        frame["pass_probability"] = pass_probability(frame).round(6)

    # Under a 2-way softmax per head, min at 0.50 is exactly the argmax rule,
    # so the sweep needs no separate argmax entry.
    thresholds = [float(t) for t in args.thresholds.split(",") if t]
    summary_rows = []
    for rule in ("min", "product"):
        for threshold in thresholds:
            label = f"{rule}_{threshold:.2f}"
            joined[f"final_score_pred_{label}"] = apply_rule(joined, threshold, rule)
            clean[f"final_score_pred_{label}"] = apply_rule(clean, threshold, rule)

            for scope, frame in (("clean", clean), ("full", joined)):
                metrics = binary_metrics(frame["final_score_true"], frame[f"final_score_pred_{label}"])
                summary_rows.append({"rule": label, "scope": scope, **metrics})

    summary = pd.DataFrame(summary_rows)

    # Threshold-free comparison of the two combiners.
    min_score = clean[["drawing_present_drawing"] + [f"{h}_{c}" for h, c in POSITIVE_CATEGORY.items()]] \
        .astype(float).min(axis=1)
    auc = {
        "product": roc_auc(clean["final_score_true"], clean["pass_probability"]),
        "min": roc_auc(clean["final_score_true"], min_score),
    }
    components = component_metrics(clean)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joined.to_csv(out_dir / "holdout_predictions_joined.csv", index=False)
    summary.to_csv(out_dir / "holdout_metrics_summary.csv", index=False)
    components.to_csv(out_dir / "holdout_component_metrics.csv", index=False)

    operating = f"final_score_pred_min_{pentagon.DEFAULT_MIN_THRESHOLD:.2f}"
    errors = clean[clean["final_score_true"] != clean[operating]] \
        if operating in clean.columns else clean.iloc[0:0]
    errors.to_csv(out_dir / "holdout_error_review.csv", index=False)

    json.dump(
        {
            "model_path": args.model_path,
            "labels_csv": args.labels_csv,
            "holdout_rows": int(len(joined)),
            "clean_rows": int(len(clean)),
            "excluded": excluded,
            "summary": summary.to_dict(orient="records"),
            "components_clean": components.to_dict(orient="records"),
            "auc_clean": auc,
            "score_calibration": calibration,
        },
        open(out_dir / "eval_summary.json", "w"),
        indent=2,
    )

    pd.set_option("display.width", 200)
    print("\nAUC on the clean subset (threshold-free):")
    print(f"  product combiner: {auc['product']:.3f}")
    print(f"  min combiner:     {auc['min']:.3f}")
    print("\nFinal-score metrics:")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nComponent accuracy (clean subset):")
    print(components.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nOutputs written to: {out_dir}")


if __name__ == "__main__":
    main()
