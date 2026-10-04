"""
Grouped k-fold cross-validation for PentagonScore.

Every drawing in the training pool is held out exactly once. For each fold the
model is trained from scratch, with the active recipe, on the other folds'
drawings (all of their orientation variants and oversampled copies) and then
scores the held-out drawings' upright images. Pooling the held-out predictions
gives per-head and final-score estimates, and a decision threshold, that were
not tuned on the fixed 48-row holdout.

All variants and copies of a drawing stay in the same fold, so nothing a fold
model is tested on was seen in training.

Example:
    python build_pentagon_augmented_csv.py ...            # writes the augmented CSV
    python cross_validate_pentagon.py --mode run
    python cross_validate_pentagon.py --mode summarize
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import dinov2_pentagon_classifier as pentagon

HEADS = {
    "drawing_present": ("drawing", "no_drawing"),
    "two_shapes": ("two_shapes", "not_two_shapes"),
    "overlapping": ("overlapping", "not_overlapping"),
    "center_four": ("center_four", "not_center_four"),
    "5_sides_left": ("five_sides", "not_five_sides"),
    "5_sides_right": ("five_sides", "not_five_sides"),
}
SCORING_COLUMNS = [f"{h}_{pos}" for h, (pos, _) in HEADS.items()]   # the drawing gate clears the threshold too
LABEL_COLUMNS = list(HEADS)


def drawing_stem(filename: pd.Series) -> pd.Series:
    return filename.astype(str).str.split("__").str[0]


def stratum(row) -> str:
    """Coarse class used to spread the rare cases evenly across folds."""
    if row["drawing_present"] == "no_drawing":
        return "no_drawing"
    if row["center_four"] == "not_center_four":
        return "not_center_four"
    if all(row[h] == pos for h, (pos, _) in HEADS.items()):
        return "pass"
    return "other_fail"


def assign_folds(drawings: pd.DataFrame, k: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    fold = pd.Series(-1, index=drawings.index)
    offset = 0
    for _, members in drawings.groupby("stratum"):
        order = rng.permutation(members.index.to_numpy())
        for i, idx in enumerate(order):
            fold[idx] = (i + offset) % k
        offset += len(order)
    return fold


def run(args):
    out_dir, ckpt_dir = Path(args.out_dir), Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(args.augmented_csv, dtype=str).fillna("")
    rows["stem"] = drawing_stem(rows["filename"])

    # One upright row per drawing: what the fold model is tested on.
    upright = rows[rows["filename"].str.endswith("__rot0.jpg")].drop_duplicates("filename").reset_index(drop=True)
    upright["stratum"] = upright.apply(stratum, axis=1)
    upright["fold"] = assign_folds(upright, args.folds, args.seed)
    upright[["stem", "filename", "stratum", "fold"]].to_csv(out_dir / "fold_assignment.csv", index=False)
    print(pd.crosstab(upright["stratum"], upright["fold"]).to_string())

    fold_of = dict(zip(upright["stem"], upright["fold"]))
    rows["fold"] = rows["stem"].map(fold_of)

    for f in range(args.folds):
        fold_out = out_dir / f"fold{f}"
        if (fold_out / "holdout_predictions_joined.csv").exists():
            print(f"fold {f}: predictions exist, skipping")
            continue
        train_csv, heldout_csv = out_dir / f"fold{f}_train.csv", out_dir / f"fold{f}_heldout.csv"
        rows[rows["fold"] != f].drop(columns=["stem", "fold"]).to_csv(train_csv, index=False)
        upright[upright["fold"] == f][["image", "filename"] + LABEL_COLUMNS].to_csv(heldout_csv, index=False)
        print(f"fold {f}: {(rows['fold'] != f).sum()} training rows, {(upright['fold'] == f).sum()} held-out drawings",
              flush=True)

        save_dir = ckpt_dir / f"fold{f}"
        subprocess.run([sys.executable, "-u", "dinov2_pentagon_classifier.py", "--mode", "train",
                        "--image_dir", ".", "--labels_csv", str(train_csv), "--save_dir", str(save_dir),
                        "--batch_size", "8", "--lp_epochs", str(args.lp_epochs),
                        "--ft_epochs", str(args.ft_epochs), "--seed", str(args.seed)], check=True)
        subprocess.run([sys.executable, "evaluate_pentagon_holdout.py",
                        "--model_path", str(save_dir / "final_model.pt"), "--labels_csv", str(heldout_csv),
                        "--image_dir", ".", "--out_dir", str(fold_out),
                        "--score_calibration", args.score_calibration], check=True)
        if not args.keep_checkpoints:
            for ckpt in save_dir.glob("*.pt"):
                ckpt.unlink()
        print(f"fold {f}: done", flush=True)
    print("All folds complete")


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def decide(df: pd.DataFrame, threshold: float) -> np.ndarray:
    """The `min` rule: every head, the drawing gate included, clears the threshold."""
    return (df["min_score"] >= threshold).to_numpy().astype(int)


def metrics(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    tp, tn = int(((y == 1) & (pred == 1)).sum()), int(((y == 0) & (pred == 0)).sum())
    fp, fn = int(((y == 0) & (pred == 1)).sum()), int(((y == 1) & (pred == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"n": len(y), "accuracy": (tp + tn) / len(y), "balanced": (sens + spec) / 2,
            "sensitivity": sens, "specificity": spec, "FP": fp, "FN": fn}


def summarize(args):
    out_dir = Path(args.out_dir)
    frames = []
    for f in range(args.folds):
        path = out_dir / f"fold{f}" / "holdout_predictions_joined.csv"
        if path.exists():
            frames.append(pd.read_csv(path, dtype={"filename": str}).assign(fold=f))
    df = pd.concat(frames, ignore_index=True)
    for head in HEADS:
        df[head] = df[head].fillna("")
    df["min_score"] = df[SCORING_COLUMNS].astype(float).min(axis=1)
    df["real"] = drawing_stem(df["filename"]).str.fullmatch(r"\d+")
    y = df["final_score_true"].astype(int).to_numpy()
    print(f"{len(df)} held-out drawings from {len(frames)} folds "
          f"({int(df['real'].sum())} participant photos, {int((~df['real']).sum())} staged)")

    print("\nPer-head, pooled over folds (argmax):")
    table = []
    for head, (pos, _) in HEADS.items():
        d = df[df[head] != ""]
        truth = (d[head] == pos).astype(int)
        pred = (d[f"{head}_pred"] == pos).astype(int)
        majority = max(truth.mean(), 1 - truth.mean())
        negatives = truth == 0
        table.append({"head": head, "n": len(d), "negatives": int(negatives.sum()),
                      "majority_%": round(100 * majority, 1),
                      "accuracy_%": round(100 * (pred == truth).mean(), 1),
                      "gain": round(100 * ((pred == truth).mean() - majority), 1),
                      "neg_recall": f"{int((pred[negatives] == 0).sum())}/{int(negatives.sum())}",
                      "pos_recall": f"{int((pred[~negatives] == 1).sum())}/{int((~negatives).sum())}",
                      "auc": round(auc(truth, d[f"{head}_{pos}"]), 3)})
    print(pd.DataFrame(table).to_string(index=False))

    thresholds = np.round(np.arange(0.30, 0.901, 0.05), 2)
    print(f"\nFinal score, pooled. AUC (min combiner) = {auc(y, df['min_score']):.3f}")
    sweep = pd.DataFrame([{"threshold": t, **metrics(y, decide(df, t))} for t in thresholds])
    print(sweep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Honest operating point: pick the threshold on the other folds, apply it to this one.
    nested_pred = np.zeros(len(df), dtype=int)
    picks = []
    for f in sorted(df["fold"].unique()):
        inside, outside = df["fold"] == f, df["fold"] != f
        best = max(thresholds, key=lambda t: (metrics(y[outside.to_numpy()], decide(df[outside], t))["balanced"], -t))
        picks.append(float(best))
        nested_pred[inside.to_numpy()] = decide(df[inside], best)
    print(f"\nThreshold chosen on the other folds, per fold: {picks}")
    print("Nested estimate (threshold never tuned on the drawings it scores):")
    rows = [{"subset": "all", **metrics(y, nested_pred)}]
    for name, mask in (("participant photos", df["real"].to_numpy()), ("staged", ~df["real"].to_numpy())):
        rows.append({"subset": name, **metrics(y[mask], nested_pred[mask])})
    for t in (0.60, 0.70):
        rows.append({"subset": f"all, fixed {t:.2f}", **metrics(y, decide(df, t))})
        rows.append({"subset": f"participant photos, fixed {t:.2f}",
                     **metrics(y[df["real"].to_numpy()], decide(df[df["real"]], t))})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # The 0-5 criteria-met score, summed from the 0/1 points on both sides.
    operating = pentagon.DEFAULT_MIN_THRESHOLD
    pred_pts = pd.DataFrame(pentagon.criterion_points(df, operating))
    true_pts = pd.DataFrame(pentagon.label_points(df))
    pred_sum, true_sum = pred_pts.sum(axis=1), true_pts.sum(axis=1)
    print(f"\nCriteria-met score (0-5) at {operating:.2f}: exact {100 * (pred_sum == true_sum).mean():.1f}%, "
          f"within one point {100 * ((pred_sum - true_sum).abs() <= 1).mean():.1f}%, "
          f"mean absolute error {(pred_sum - true_sum).abs().mean():.2f}, "
          f"mean predicted {pred_sum.mean():.2f} vs true {true_sum.mean():.2f}")
    print(pd.crosstab(true_sum.rename("true"), pred_sum.rename("model")).to_string())
    print("Per-point agreement:", {h: f"{100 * (pred_pts[h] == true_pts[h]).mean():.1f}%" for h in pred_pts})

    rng = np.random.default_rng(0)
    acc, aucs = [], []
    for _ in range(2000):
        i = rng.integers(0, len(df), len(df))
        acc.append((nested_pred[i] == y[i]).mean())
        aucs.append(auc(y[i], df["min_score"].to_numpy()[i]))
    print(f"\nBootstrap 95% CI: nested accuracy [{np.percentile(acc, 2.5):.3f}, {np.percentile(acc, 97.5):.3f}], "
          f"AUC [{np.nanpercentile(aucs, 2.5):.3f}, {np.nanpercentile(aucs, 97.5):.3f}]")

    df.assign(final_score_pred_nested=nested_pred).to_csv(out_dir / "cv_predictions_pooled.csv", index=False)
    print(f"Pooled predictions written to: {out_dir / 'cv_predictions_pooled.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["run", "summarize"], default="run")
    parser.add_argument("--augmented_csv", default="./pentagon/train_augmented_oversampled.csv")
    parser.add_argument("--out_dir", default="./pentagon/eval/cv5")
    parser.add_argument("--ckpt_dir", default="./pentagon/checkpoints/cv5")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--lp_epochs", type=int, default=5)
    parser.add_argument("--ft_epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep_checkpoints", action="store_true")
    parser.add_argument("--score_calibration", default="center_four=2.0",
                        help="Passed to the per-fold evaluation; must match the oversampling in --augmented_csv "
                             "('none' to score the raw probabilities)")
    args = parser.parse_args()
    run(args) if args.mode == "run" else summarize(args)


if __name__ == "__main__":
    main()
