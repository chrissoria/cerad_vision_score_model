"""
DINOv2 Multi-Head Image Classifier for Pentagon Drawing Analysis.

This starter reuses the cube classifier training/inference engine with an
overlapping-shapes label schema. Confirm the scoring dimensions
in pentagon/README.md before training a production checkpoint.
"""

import argparse

import dinov2_cube_classifier as engine


PENTAGON_DIMENSION_CONFIG = {
    "drawing_present": {
        "categories": ["drawing", "no_drawing"],
        "descriptions": {
            "drawing": "The image contains a participant drawing",
            "no_drawing": "The image does not contain a participant drawing",
        },
        "na_allowed": False,
    },
    "two_shapes": {
        "categories": ["two_shapes", "not_two_shapes"],
        "descriptions": {
            "two_shapes": "Two recognizable shapes are present",
            "not_two_shapes": "Two recognizable shapes are not present",
        },
        "na_allowed": True,
    },
    "overlapping": {
        "categories": ["overlapping", "not_overlapping"],
        "descriptions": {
            "overlapping": "The two pentagons overlap",
            "not_overlapping": "The two pentagons do not overlap",
        },
        "na_allowed": True,
    },
    "center_four": {
        "categories": ["center_four", "not_center_four"],
        "descriptions": {
            "center_four": "The overlap/crossing area creates a four-sided figure",
            "not_center_four": "The overlap/crossing area does not create a four-sided figure",
        },
        "na_allowed": True,
    },
    "5_sides_left": {
        "categories": ["five_sides", "not_five_sides"],
        "descriptions": {
            "five_sides": "The left shape has five distinct sides",
            "not_five_sides": "The left shape does not have five distinct sides",
        },
        "na_allowed": True,
    },
    "5_sides_right": {
        "categories": ["five_sides", "not_five_sides"],
        "descriptions": {
            "five_sides": "The right shape has five distinct sides",
            "not_five_sides": "The right shape does not have five distinct sides",
        },
        "na_allowed": True,
    },
}


def get_pentagon_train_transforms(image_size: int = 224):
    """Training transforms that preserve pentagon left/right semantics."""
    return engine.transforms.Compose([
        engine.transforms.RandomResizedCrop(image_size, scale=(0.9, 1.0), ratio=(0.9, 1.1)),
        engine.transforms.RandomRotation(degrees=7, fill=(255, 255, 255)),
        engine.transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.05),
        engine.transforms.ToTensor(),
        engine.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_pentagon_val_transforms(image_size: int = 224):
    """Validation transforms for pentagon drawings."""
    return engine.transforms.Compose([
        engine.transforms.Resize(int(image_size * 1.14)),
        engine.transforms.CenterCrop(image_size),
        engine.transforms.ToTensor(),
        engine.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_pentagon_tta_transforms(image_size: int = 224):
    """TTA transforms without horizontal flips."""
    return [get_pentagon_val_transforms(image_size)]


# Positive category per scoring head, used by the component-probability rule.
POSITIVE_CATEGORY = {
    "two_shapes": "two_shapes",
    "overlapping": "overlapping",
    "center_four": "center_four",
    "5_sides_left": "five_sides",
    "5_sides_right": "five_sides",
}


DEFAULT_PRODUCT_THRESHOLD = 0.5
DEFAULT_MIN_THRESHOLD = 0.70

# Heads whose negative class was oversampled in training, with the factor. Oversampling
# shifts a head's scores toward the negative answer; scoring undoes that known shift so one
# threshold means the same thing for every head. Must match --oversample in
# build_pentagon_augmented_csv.py. `drawing_present` is oversampled too but is deliberately
# left alone: the gate depends on that shift to recognise stimulus-only pages.
DEFAULT_SCORE_CALIBRATION = {"center_four": 2.0}


def parse_score_calibration(spec, checkpoint=None):
    """Resolve a --score_calibration value into a {head: factor} dict.

    "checkpoint" reads the `score_calibration` field saved with the model (none if
    absent, so checkpoints trained without oversampling are scored as before);
    "none" disables it; otherwise "head=factor[,head=factor]".
    """
    if spec is None or spec == "checkpoint":
        return dict((checkpoint or {}).get("score_calibration", {}))
    if spec == "none":
        return {}
    return {head: float(factor) for head, factor in (item.split("=") for item in spec.split(","))}


def apply_score_calibration(results_df, calibration):
    """Undo training-time oversampling in the positive-class probabilities, in place.

    A head trained with its negative class repeated k times reports p; the probability
    under the natural class balance is k*p / (k*p + 1 - p). The reported value is kept in
    a `<column>_raw` column, and `<head>_pred` stays the model's own most likely answer.
    """
    for head, factor in (calibration or {}).items():
        positive = POSITIVE_CATEGORY[head]
        negative = next(c for c in PENTAGON_DIMENSION_CONFIG[head]["categories"] if c != positive)
        column = f"{head}_{positive}"
        if f"{column}_raw" in results_df.columns:
            continue
        raw = results_df[column].astype(float)
        results_df[f"{column}_raw"] = raw
        adjusted = factor * raw / (factor * raw + (1 - raw))
        results_df[column] = adjusted.round(6)
        results_df[f"{head}_{negative}"] = (1 - adjusted).round(6)
    return results_df


def criterion_points(results_df, threshold=DEFAULT_MIN_THRESHOLD):
    """0/1 point per scoring criterion from the model's probabilities.

    A criterion earns its point when its head scores at least `threshold` and the
    criteria it depends on were met, mirroring the labeling rules: nothing is
    earned without a drawing, the overlap and side counts need two shapes, and
    the four-sided crossing needs an overlap.
    """
    def clears(column):
        return results_df[column].astype(float).ge(threshold)

    drawing = clears("drawing_present_drawing")
    two_shapes = drawing & clears("two_shapes_two_shapes")
    overlapping = two_shapes & clears("overlapping_overlapping")
    earned = {
        "two_shapes": two_shapes,
        "overlapping": overlapping,
        "center_four": overlapping & clears("center_four_center_four"),
        "5_sides_left": two_shapes & clears("5_sides_left_five_sides"),
        "5_sides_right": two_shapes & clears("5_sides_right_five_sides"),
    }
    return {head: earned[head].astype(int) for head in POSITIVE_CATEGORY}


def label_points(labels_df):
    """The same 0/1 points from a rater's labels; a blank (not applicable) label earns 0."""
    drawing = labels_df["drawing_present"].eq("drawing")
    return {head: (drawing & labels_df[head].eq(positive)).astype(int)
            for head, positive in POSITIVE_CATEGORY.items()}


def rubric_criteria(points):
    """The two criteria of the survey's scoring rule, from the 0/1 points.

    Item 32 awards one point "si el sujeto dibuja: (a) dos pentagonos (figuras con 5
    lados) superpuestos, Y (b) el punto de cruce crea una figura de 4 lados."
    (a) needs two shapes that overlap and both have five sides; (b) needs the
    crossing region to be four-sided. Works on model points and label points alike.
    """
    criterion_a = points["overlapping"] & points["5_sides_left"] & points["5_sides_right"] & points["two_shapes"]
    criterion_b = points["overlapping"] & points["center_four"]
    return criterion_a, criterion_b


def add_score_columns(results_df, score_threshold=None, score_rule="min", score_calibration=None):
    """Add the per-check points, the two survey criteria, the joint pass probability, and the 0-1 score.

    Two combiner rules collapse the per-head probabilities into one pass/fail
    decision:

    `min` (default): require every head, the `drawing_present` gate included, to
        clear the threshold independently, i.e.
        `min(component probabilities) >= threshold`. This mirrors the CERAD
        rubric, which is conjunctive and per-criterion, so a rejected drawing
        names the criterion that failed and the threshold keeps the same meaning
        across checkpoints and shapes. With a 2-way softmax per head, threshold
        0.50 is exactly the argmax rule.

    `product`: multiply the head probabilities into a single joint pass
        probability and threshold that once. Because the heads are trained with
        dependency masking -- `center_four` only sees overlapping drawings, the
        side-count heads only see two-shape drawings -- each head estimates
        P(criterion | parent satisfied), so this is the chain-rule factorization
        of P(pass) rather than an independence assumption. It ranks slightly
        better (AUC +0.03, 95% CI crossing zero at n=47), but its threshold is
        implicitly a function of how many heads there are and how confident they
        are, so it does not transfer across models. Prefer it for ordering a
        manual-review queue, not for the pass/fail decision.

    `pass_probability` is always emitted so the review queue can be ranked by it
    regardless of which rule makes the decision.

    Under `min` the score follows the survey's rule for item 32: `criterion_a_pred`
    (two five-sided figures that overlap) and `criterion_b_pred` (the crossing is
    four-sided) are each 0/1, and `final_score_pred` is 1 only when both are 1.
    The five `<head>_point` columns are the model's finer checks that the two
    criteria are assembled from; see `criterion_points` and `rubric_criteria`.
    Under `product` the same columns are emitted, but the final score comes from
    the joint probability and can disagree with them.

    `score_calibration` ({head: factor}) corrects heads trained with an oversampled
    negative class before either rule is applied; see `apply_score_calibration`.
    """
    apply_score_calibration(results_df, score_calibration)
    if score_rule not in ("min", "product"):
        raise ValueError(f"Unknown score_rule: {score_rule!r} (expected 'product' or 'min')")

    point_threshold = score_threshold if (score_rule == "min" and score_threshold is not None) \
        else DEFAULT_MIN_THRESHOLD
    points = criterion_points(results_df, point_threshold)
    for head, earned in points.items():
        results_df[f"{head}_point"] = earned
    criterion_a, criterion_b = rubric_criteria(points)
    results_df["criterion_a_pred"] = criterion_a
    results_df["criterion_b_pred"] = criterion_b

    pass_probability = results_df["drawing_present_drawing"].astype(float)
    for head, positive in POSITIVE_CATEGORY.items():
        pass_probability = pass_probability * results_df[f"{head}_{positive}"].astype(float)
    results_df["pass_probability"] = pass_probability.round(6)

    if score_rule == "product":
        threshold = DEFAULT_PRODUCT_THRESHOLD if score_threshold is None else score_threshold
        results_df["final_score_pred"] = (pass_probability >= threshold).astype(int)
    else:
        results_df["final_score_pred"] = (criterion_a & criterion_b).astype(int)

    return results_df


def configure_engine():
    """Install pentagon dimensions into the reused training engine."""
    engine.DIMENSION_CONFIG = PENTAGON_DIMENSION_CONFIG
    engine.DIMENSIONS = list(PENTAGON_DIMENSION_CONFIG.keys())

    # The reused engine stores DIMENSION_CONFIG in defaults at import time.
    engine.MultiLabelDrawingDataset.__init__.__defaults__ = (PENTAGON_DIMENSION_CONFIG,)
    engine.DINOv2MultiHeadClassifier.__init__.__defaults__ = (
        PENTAGON_DIMENSION_CONFIG,
        "facebook/dinov2-base",
        0.5,
        True,
    )
    engine.get_train_transforms = get_pentagon_train_transforms
    engine.get_val_transforms = get_pentagon_val_transforms
    engine.get_tta_transforms = get_pentagon_tta_transforms


def main():
    configure_engine()

    parser = argparse.ArgumentParser(
        description="DINOv2 Multi-Head Classifier for Pentagon Drawing Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dinov2_pentagon_classifier.py --mode train --image_dir . --labels_csv ./pentagon/train_data.csv --save_dir ./pentagon/checkpoints
  python dinov2_pentagon_classifier.py --mode inference --image_dir ./test --model_path ./pentagon/checkpoints/final_model.pt
        """,
    )

    parser.add_argument("--mode", type=str, default="train", choices=["train", "inference"])

    parser.add_argument("--image_dir", type=str, help="Directory containing images")
    parser.add_argument("--labels_csv", type=str, help="Path to labels CSV")
    parser.add_argument("--save_dir", type=str, default="./pentagon/checkpoints")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lp_epochs", type=int, default=30)
    parser.add_argument("--ft_epochs", type=int, default=20)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--model_path", type=str)
    parser.add_argument("--image_path", type=str)
    parser.add_argument("--output_csv", type=str, default=None)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument(
        "--score_rule",
        type=str,
        default="min",
        choices=["min", "product"],
        help="How per-head probabilities collapse into one pass/fail decision. "
             "'min' (default) requires every criterion to clear the threshold, matching "
             "the conjunctive CERAD rubric and naming which criterion failed; "
             "'product' thresholds the joint pass probability -- better for ranking a "
             "review queue, but its threshold does not transfer across models.",
    )
    parser.add_argument(
        "--score_threshold",
        type=float,
        default=None,
        help=f"Decision threshold. Defaults to {DEFAULT_MIN_THRESHOLD} for --score_rule min "
             f"and {DEFAULT_PRODUCT_THRESHOLD} for --score_rule product. Under 'min', 0.50 "
             "reproduces the plain argmax rule. Recalibrate on the validation split after retraining.",
    )
    parser.add_argument(
        "--score_calibration",
        type=str,
        default="checkpoint",
        help="Correction for heads trained with an oversampled negative class: 'checkpoint' "
             "(default) uses the factors saved with the model, 'none' disables it, or give "
             "them explicitly, e.g. 'center_four=2.0'.",
    )

    args = parser.parse_args()

    if args.mode == "train":
        if not args.image_dir or not args.labels_csv:
            parser.error("Training requires --image_dir and --labels_csv")

        engine.run_lpft_training(
            image_dir=args.image_dir,
            labels_csv=args.labels_csv,
            save_dir=args.save_dir,
            batch_size=args.batch_size,
            lp_epochs=args.lp_epochs,
            ft_epochs=args.ft_epochs,
            val_split=args.val_split,
            seed=args.seed,
        )
    else:
        if not args.model_path:
            parser.error("Inference requires --model_path")
        if not args.image_dir and not args.image_path:
            parser.error("Inference requires --image_dir or --image_path")

        input_data = args.image_dir or args.image_path
        results_df = engine.classify(
            input_data=input_data,
            model_path=args.model_path,
            use_tta=not args.no_tta,
        )
        checkpoint = engine.torch.load(args.model_path, map_location="cpu", weights_only=False)
        results_df = add_score_columns(
            results_df,
            score_threshold=args.score_threshold,
            score_rule=args.score_rule,
            score_calibration=parse_score_calibration(args.score_calibration, checkpoint),
        )

        output_csv = args.output_csv or "pentagon_predictions.csv"
        results_df.to_csv(output_csv, index=False)
        print(f"CSV saved to: {output_csv}")
        print("\nSample predictions:")
        print(results_df.head().to_string())


if __name__ == "__main__":
    main()
