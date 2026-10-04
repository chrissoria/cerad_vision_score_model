"""
Build the orientation-augmented, class-oversampled PentagonScore training set.

Each labeled drawing is EXIF-uprighted and written out in six orientation
variants, with labels transformed per variant rather than copied:

    rot0     unchanged
    rot180   5_sides_left <-> 5_sides_right swapped
    hflip    5_sides_left <-> 5_sides_right swapped
    vflip    unchanged
    rot90    side-count heads blanked (left/right undefined; masked from loss)
    rot270   side-count heads blanked

With --quarter_turn_sides keep_if_equal the rot90/rot270 variants keep their
side-count labels when both shapes have the same label, so the side-count heads
also train on sideways pages; they stay blank only when the two labels differ.

Rare classes are then oversampled by repeating every variant row of a drawing,
so a constant predictor stops being a near-optimal solution to the loss:

    --oversample drawing_present=no_drawing:3 center_four=not_center_four:2

repeats each matching drawing's rows 3x / 2x in total. Repeated rows point at
the same image files; the training transforms randomise each copy.

The output CSV carries a `group` column. By default every row is its own group,
which reproduces the row-level split used by `best_pilot_augmented_1932.pt`;
pass --grouped_split to keep all variants and copies of a drawing together.

Example:
    python build_pentagon_augmented_csv.py \
        --labels_csv ./pentagon/train_data.csv \
        --image_out_dir ./pentagon/augmented_images \
        --output_csv ./pentagon/train_augmented_oversampled.csv \
        --oversample drawing_present=no_drawing:3 center_four=not_center_four:2
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

SIDE_HEADS = ("5_sides_left", "5_sides_right")

# name -> (PIL transform or None, side-count label handling)
VARIANTS = {
    "rot0": (None, "keep"),
    "rot180": (Image.Transpose.ROTATE_180, "swap"),
    "hflip": (Image.Transpose.FLIP_LEFT_RIGHT, "swap"),
    "vflip": (Image.Transpose.FLIP_TOP_BOTTOM, "keep"),
    "rot90": (Image.Transpose.ROTATE_90, "blank"),
    "rot270": (Image.Transpose.ROTATE_270, "blank"),
}


def parse_oversample(specs):
    """Parse `column=value:factor` specs into (column, value, factor) tuples."""
    rules = []
    for spec in specs or []:
        target, factor = spec.rsplit(":", 1)
        column, value = target.split("=", 1)
        rules.append((column, value, int(factor)))
    return rules


def repeat_factor(row, rules):
    """Largest oversampling factor whose condition the row matches (1 if none)."""
    factor = 1
    for column, value, rule_factor in rules:
        if str(row.get(column, "")) == value:
            factor = max(factor, rule_factor)
    return factor


def transform_labels(row, handling, keep_equal_sides=False):
    out = row.copy()
    if handling == "swap":
        out["5_sides_left"], out["5_sides_right"] = row["5_sides_right"], row["5_sides_left"]
    elif handling == "blank":
        # On a quarter-turn the two shapes are stacked, so "left" and "right" are undefined.
        # When both shapes carry the same label that does not matter and the label can stay.
        if not (keep_equal_sides and row["5_sides_left"] == row["5_sides_right"]):
            for head in SIDE_HEADS:
                out[head] = ""
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--image_dir", default=".", help="Joined with relative `image` paths")
    parser.add_argument("--image_out_dir", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--oversample", nargs="*", default=[],
                        help="column=value:factor, e.g. center_four=not_center_four:2")
    parser.add_argument("--max_side", type=int, default=1024,
                        help="Downscale the long side to this many pixels (model input is 224)")
    parser.add_argument("--quarter_turn_sides", choices=["blank", "keep_if_equal"], default="blank",
                        help="Side-count labels on the rot90/rot270 variants: always blank (as in "
                             "best_pilot_oversample_2796), or kept when both shapes have the same label")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip_missing", action="store_true",
                        help="Drop rows whose source image no longer exists instead of failing")
    parser.add_argument("--grouped_split", action="store_true",
                        help="Group variants/copies of a drawing for the train/val split")
    args = parser.parse_args()

    labels_df = pd.read_csv(args.labels_csv, dtype=str).fillna("")
    rules = parse_oversample(args.oversample)
    out_dir = Path(args.image_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def source_path(row):
        return row["image"] if os.path.isabs(row["image"]) else os.path.join(args.image_dir, row["image"])

    def variant_path(row, name):
        return out_dir / f"{Path(row['filename']).stem}__{name}.jpg"

    def write_variants(row):
        if all(variant_path(row, name).exists() for name in VARIANTS):
            return
        base = ImageOps.exif_transpose(Image.open(source_path(row))).convert("RGB")
        base.thumbnail((args.max_side, args.max_side), Image.Resampling.LANCZOS)
        for name, (transpose, _) in VARIANTS.items():
            img = base if transpose is None else base.transpose(transpose)
            img.save(variant_path(row, name), quality=95)

    # Source images may stream from a network drive, so fetch them in parallel.
    records = [row for _, row in labels_df.iterrows()]
    missing = [row["filename"] for row in records if not os.path.exists(source_path(row))]
    if missing and not args.skip_missing:
        raise FileNotFoundError(f"{len(missing)} source images missing, e.g. {missing[:3]}; "
                                "pass --skip_missing to build without them")
    if missing:
        print(f"Skipping {len(missing)} rows with missing source images: {', '.join(missing)}")
        records = [row for row in records if row["filename"] not in set(missing)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(write_variants, records), 1):
            if i % 25 == 0:
                print(f"  {i}/{len(records)} drawings staged", flush=True)

    rows = []
    for row in records:
        stem = Path(row["filename"]).stem
        factor = repeat_factor(row, rules)
        for name, (_, handling) in VARIANTS.items():
            dst = variant_path(row, name)
            variant_row = transform_labels(row, handling, args.quarter_turn_sides == "keep_if_equal")
            variant_row["image"] = str(dst.resolve())
            variant_row["filename"] = dst.name
            for copy in range(factor):
                out = variant_row.copy()
                out["group"] = stem if args.grouped_split else f"{dst.stem}__copy{copy}"
                rows.append(out)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.output_csv, index=False)

    n = len(out_df)
    print(f"{len(records)} drawings -> {n} rows ({out_df['group'].nunique()} split groups)")
    for column, value, factor in rules:
        k = (out_df[column] == value).sum()
        labeled = (out_df[column] != "").sum()
        print(f"  {column}={value} x{factor}: {k} rows = {100 * k / n:.1f}% of all rows, "
              f"{100 * k / labeled:.1f}% of rows labeled for {column}")
    print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    main()
