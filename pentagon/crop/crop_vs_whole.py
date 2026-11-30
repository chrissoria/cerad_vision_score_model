"""
Step B for pentagons (CROP_METHOD.md step 8): does scoring the CROP work as well as scoring the whole photo, when
both scorers are trained on the same images with the same recipe and tested on drawings neither has seen?

Two PentagonScore models, the v3 recipe (pentagon/README.md "Commands": six orientation variants, oversample
no_drawing x3 and not_center_four x2, quarter-turn sides kept if equal; LP 5 + FT 3 epochs, batch 8, seed 42):
  whole  trained on the staged upright whole photos
  crop   trained on pentagon crops (verified drawn_pentagons box, pad 0.5; any verified printed figure outside the
         drawing's own box painted white, as crop_pentagon() does); images with no drawing stay whole
Training images = PentagonCrop's training split of the labelled images (images.csv set == "bench", holdout == 0).
Scoring = the v3 operating rule: min rule at 0.70, center_four calibration 2.0.

Tests (crop model gets the real pipeline: PentagonCrop output; a photo the cropper declines = no drawing = 0):
  1. PentagonCrop's held-out labelled images (holdout == 1, includes PentagonScore's 48-image holdout) vs the labels
  2. the locked test half of the independent rescoring sheet (pentagon/eval/sheet_scored/split.csv, half == "test",
     918 drawings never labelled or trained on) vs the sheet's 0/1/2 (pass = 2), as in the PentagonScore README

    python pentagon/crop/crop_vs_whole.py prepare | train whole | train crop | predict | eval
    python pentagon/crop/crop_vs_whole.py train final     # step 9: crop scorer on all labels -> stepB/ckpt_final
"""
import os, re, sys, subprocess
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); os.chdir(ROOT)
C = "pentagon/crop"; B = f"{C}/stepB"
PAD = 0.5
SHEET = "pentagon/eval/sheet_scored"
HEADS = ["drawing_present", "two_shapes", "overlapping", "center_four", "5_sides_left", "5_sides_right"]

def key(s):
    m = re.search(r"(\d{10,})", str(s)); return m.group(1) if m else None
def stem_of(fn):
    return key(fn) or os.path.splitext(os.path.basename(str(fn)))[0]

def labels():
    lab = pd.concat([pd.read_csv(f"pentagon/{f}", dtype=str) for f in ("train_data.csv", "test_data.csv")])
    lab["stem"] = lab.filename.map(stem_of)
    lab = lab.drop_duplicates("stem")[["stem"] + HEADS]
    imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
    rv = pd.read_csv(f"{C}/review_decisions.csv", dtype={"stem": str})
    imgs = imgs[(imgs.set == "bench") & imgs.stem.isin(rv[rv.excluded == 0].stem)]
    return imgs[["stem", "holdout", "w", "h", "country"]].merge(lab, on="stem")

def crop_box(im, b, printed, pad=PAD):
    """crop the drawn box with padding; paint printed boxes white outside the drawn box"""
    x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1; W, H = im.size
    X1, Y1, X2, Y2 = max(0, x1 - pad * w), max(0, y1 - pad * h), min(W, x2 + pad * w), min(H, y2 + pad * h)
    c = im.crop((int(X1), int(Y1), int(X2), int(Y2)))
    if len(printed):
        m = Image.new("L", c.size, 0); d = ImageDraw.Draw(m)
        for p in printed: d.rectangle([p[0] - X1, p[1] - Y1, p[2] - X1, p[3] - Y1], fill=255)
        d.rectangle([x1 - X1, y1 - Y1, x2 - X1, y2 - Y1], fill=0)
        c.paste((255, 255, 255), mask=m)
    return c

def prepare():
    for k in ("whole", "crop"): os.makedirs(f"{B}/{k}", exist_ok=True)
    d = labels(); boxes = pd.read_csv(f"{C}/boxes.csv", dtype={"stem": str})
    for r in d.itertuples():
        im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
        im.save(f"{B}/whole/{r.stem}.jpg", quality=95)
        b = boxes[boxes.stem == r.stem]
        dr = b[b["class"] == "drawn_pentagons"]
        if len(dr):
            pr = b[b["class"] == "printed_pentagons"][["x1", "y1", "x2", "y2"]].values
            im = crop_box(im, dr[["x1", "y1", "x2", "y2"]].values[0], pr)
        im.save(f"{B}/crop/{r.stem}.jpg", quality=95)
    for k in ("whole", "crop"):
        tr = d[d.holdout == 0].assign(image=lambda x: os.path.abspath(f"{B}/{k}") + "/" + x.stem + ".jpg",
                                      filename=lambda x: x.stem + ".jpg")
        tr[["image", "filename"] + HEADS].to_csv(f"{B}/train_labels_{k}.csv", index=False)
    d.to_csv(f"{B}/split.csv", index=False)
    print(f"train {int((d.holdout == 0).sum())} | test {int((d.holdout == 1).sum())} "
          f"({d[d.holdout == 1].drawing_present.value_counts().to_dict()})")

def final_labels():
    """the final scorer (step 9) trains on crops of ALL labelled images (held-out ones included), as for CircleScore-crop"""
    d = labels().assign(image=lambda x: os.path.abspath(f"{B}/crop") + "/" + x.stem + ".jpg", filename=lambda x: x.stem + ".jpg")
    d[["image", "filename"] + HEADS].to_csv(f"{B}/train_labels_final.csv", index=False)
    print(f"final scorer: {len(d)} labelled images ({d.drawing_present.value_counts().to_dict()})")

def train(kind):
    run = lambda *a: subprocess.run([sys.executable, *a], check=True)
    run("build_pentagon_augmented_csv.py", "--labels_csv", f"{B}/train_labels_{kind}.csv",
        "--image_out_dir", f"{B}/aug_{kind}", "--output_csv", f"{B}/train_aug_{kind}.csv",
        "--oversample", "drawing_present=no_drawing:3", "center_four=not_center_four:2",
        "--quarter_turn_sides", "keep_if_equal", "--skip_missing")
    run("dinov2_pentagon_classifier.py", "--mode", "train", "--image_dir", ".", "--labels_csv", f"{B}/train_aug_{kind}.csv",
        "--save_dir", f"{B}/ckpt_{kind}", "--batch_size", "8", "--lp_epochs", "5", "--ft_epochs", "3", "--seed", "42")

def infer(model, image_dir, out_csv):
    subprocess.run([sys.executable, "dinov2_pentagon_classifier.py", "--mode", "inference", "--image_dir", image_dir,
                    "--model_path", model, "--output_csv", out_csv, "--score_calibration", "center_four=2.0"], check=True)

def predict():
    """stage the test inputs (whole photos / cropper output) for both tests, then run both models"""
    from crop_pentagon import load_cropper, crop_pentagon
    m = load_cropper()
    d = pd.read_csv(f"{B}/split.csv", dtype={"stem": str}); te = d[d.holdout == 1]
    sh = pd.read_csv(f"{SHEET}/split.csv", dtype={"stem": str}); sh = sh[sh.half == "test"]
    rows = []
    for test, items in (("held", [(s, f"{C}/images/{s}.jpg") for s in te.stem]),
                        ("sheet", [(s, f"{SHEET}/images/{s}.jpg") for s in sh.stem])):
        for k in ("whole", "crop"): os.makedirs(f"{B}/test_{test}_{k}", exist_ok=True)
        for s, path in items:
            if not os.path.exists(path):
                rows.append(dict(test=test, stem=s, cropped=None)); continue
            im = Image.open(path).convert("RGB")
            if not os.path.exists(f"{B}/test_{test}_whole/{s}.jpg"): im.save(f"{B}/test_{test}_whole/{s}.jpg", quality=95)
            c, meta = crop_pentagon(m, im, pad=PAD)
            if c is not None: c.save(f"{B}/test_{test}_crop/{s}.jpg", quality=95)
            rows.append(dict(test=test, stem=s, cropped=int(c is not None), crop_score=meta["score"]))
    pd.DataFrame(rows).to_csv(f"{B}/test_crops.csv", index=False)
    for test in ("held", "sheet"):
        for k in ("whole", "crop"):
            infer(f"{B}/ckpt_{k}/final_model.pt", f"{B}/test_{test}_{k}", f"{B}/pred_{test}_{k}.csv")

T = 0.70
def score_cols(p):
    """0/1 pass and the 0-2 score (one point for two five-sided shapes, one for a four-sided crossing)"""
    two = (p.drawing_present_drawing >= T) & (p.two_shapes_two_shapes >= T)
    sides = two & (p["5_sides_left_five_sides"] >= T) & (p["5_sides_right_five_sides"] >= T)
    cross = two & (p.overlapping_overlapping >= T) & (p.center_four_center_four >= T)
    return p.final_score_pred.astype(int), (sides.astype(int) + cross.astype(int))

def wk(a, b, k=3):
    O = np.zeros((k, k))
    for i, j in zip(a, b): O[i, j] += 1
    W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1); E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()

def load_pred(test, kind, stems):
    p = pd.read_csv(f"{B}/pred_{test}_{kind}.csv"); p["stem"] = p.image.map(lambda s: os.path.splitext(os.path.basename(str(s)))[0])
    p = p.set_index("stem").reindex(stems)
    b, s = score_cols(p.fillna(0))   # crop model: a photo the cropper declined has no row -> 0 / fail
    return b.values, s.values

def evaluate():
    from dinov2_pentagon_classifier import label_points, rubric_criteria
    d = pd.read_csv(f"{B}/split.csv", dtype={"stem": str}); te = d[d.holdout == 1].reset_index(drop=True)
    pts = label_points(te.fillna("")); a, bb = rubric_criteria(pts)
    y = (a & bb).astype(int).values
    y2 = ((pts["two_shapes"] & pts["5_sides_left"] & pts["5_sides_right"]) + (pts["overlapping"] & pts["center_four"])).values
    out = []
    print(f"== test 1: PentagonCrop's held-out labelled images: {len(te)} (pass {y.sum()}, fail {len(y) - y.sum()})")
    for k in ("whole", "crop"):
        b, s = load_pred("held", k, te.stem)
        nd = (te.drawing_present == "no_drawing").values
        print(f"{k:6s} 0/1 agree {np.mean(b == y):.1%} ({int((b == y).sum())}/{len(y)}) | 0-2 exact {np.mean(s == y2):.1%}, within one "
              f"{np.mean(abs(s - y2) <= 1):.1%}, wkappa {wk(s, y2):.2f} | no-drawing pages scored 0: {int((s[nd] == 0).sum())}/{int(nd.sum())}")
        out.append(dict(test="held", model=k, n=len(y), agree01=np.mean(b == y), exact012=np.mean(s == y2), wkappa=wk(s, y2)))
    sh = pd.read_csv(f"{SHEET}/split.csv", dtype={"stem": str}); sh = sh[sh.half == "test"].reset_index(drop=True)
    y2 = sh.sheet_score.astype(int).values; y = (y2 == 2).astype(int)
    print(f"\n== test 2: locked test half of the rescoring sheet: {len(sh)} (sheet 0/1/2: {np.bincount(y2).tolist()})")
    for k in ("whole", "crop"):
        b, s = load_pred("sheet", k, sh.stem)
        for name, msk in (("all", np.ones(len(sh), bool)), ("DR", (sh.country == "DR").values), ("Cuba", (sh.country == "CU").values)):
            print(f"{k:6s} {name:5s} n={msk.sum():<4} 0/1 agree {np.mean(b[msk] == y[msk]):.1%} | pass rate {b[msk].mean():.1%} (sheet {y[msk].mean():.1%}) | "
                  f"0-2 exact {np.mean(s[msk] == y2[msk]):.1%}, within one {np.mean(abs(s[msk] - y2[msk]) <= 1):.1%}, wkappa {wk(s[msk], y2[msk]):.2f}")
        out.append(dict(test="sheet", model=k, n=len(y), agree01=np.mean(b == y), exact012=np.mean(s == y2), wkappa=wk(s, y2)))
    rng = np.random.default_rng(0)
    bw, sw = load_pred("sheet", "whole", sh.stem); bc, sc = load_pred("sheet", "crop", sh.stem)
    for label, a_, b_ in (("0/1 agreement", bw == y, bc == y), ("0-2 exact", sw == y2, sc == y2)):
        dd = b_.astype(float) - a_.astype(float); bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(4000)]
        print(f"crop minus whole, {label}: {100 * dd.mean():+.1f} pts (95% CI {100 * np.percentile(bs, 2.5):+.1f} to {100 * np.percentile(bs, 97.5):+.1f})")
    tc = pd.read_csv(f"{B}/test_crops.csv", dtype={"stem": str})
    print("cropper declined:", tc.groupby("test").cropped.apply(lambda s: int((s == 0).sum())).to_dict())
    pd.DataFrame(out).to_csv(f"{B}/summary.csv", index=False)

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "prepare": prepare()
    elif a == "train": (final_labels() if sys.argv[2] == "final" else None, train(sys.argv[2]))
    elif a == "predict": predict()
    elif a == "eval": evaluate()
