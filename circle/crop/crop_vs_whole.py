"""
Step B check: does scoring the CROP work as well as scoring the whole photo, when both scorers are trained
on the same images and tested on drawings neither has seen?

Two CircleScore models (same DINOv2 LP-FT recipe, same seed, same split):
  whole  trained on the staged whole photos
  crop   trained on circle crops (verified drawn-circle box, pad 0.5); images with no drawn circle stay whole
Split = CircleCrop's: images.csv set == "bench", holdout == 0 to train, holdout == 1 to test (unique stems,
labels from circle/train_data.csv, then test_data.csv for any stem not in train).
Test: whole model on the whole photo; crop model on the CircleCrop output (the real pipeline: a photo the
cropper declines gets 0 = no circle).  Metrics vs Chris's 0-2 label (0 if no circle, +1 closed, +1 circular).

    python circle/crop/crop_vs_whole.py prepare | train whole | train crop | eval
"""
import os, sys
import numpy as np, pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
os.chdir(ROOT)
C = "circle/crop"; B = f"{C}/stepB"
PAD = 0.5

def labels():
    out = []
    for f in ("circle/train_data.csv", "circle/test_data.csv"):
        d = pd.read_csv(f); d["stem"] = d.image.str.extract(r"(\d{10,})")[0]; out.append(d)
    lab = pd.concat(out).drop_duplicates("stem")[["stem", "presence", "closure", "circularity"]]
    imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
    imgs = imgs.dropna(subset=["stem"])
    return imgs[imgs.set == "bench"][["stem", "holdout", "w", "h"]].merge(lab.dropna(subset=["stem"]), on="stem")

def score012(presence, closure, circularity):
    return 0 if presence != "circle" else int(closure == "closed") + int(circularity == "circular")

def prepare():
    os.makedirs(f"{B}/whole", exist_ok=True); os.makedirs(f"{B}/crop", exist_ok=True)
    d = labels(); boxes = pd.read_csv(f"{C}/boxes.csv", dtype={"stem": str})
    for r in d.itertuples():
        im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
        im.save(f"{B}/whole/{r.stem}.jpg", quality=95)
        b = boxes[(boxes.stem == r.stem) & (boxes["class"] == "drawn_circle")]
        if len(b):
            b = b.assign(a=(b.x2 - b.x1) * (b.y2 - b.y1)).sort_values("a", ascending=False).iloc[0]
            w, h = b.x2 - b.x1, b.y2 - b.y1
            im = im.crop((int(max(0, b.x1 - PAD * w)), int(max(0, b.y1 - PAD * h)),
                          int(min(r.w, b.x2 + PAD * w)), int(min(r.h, b.y2 + PAD * h))))
        im.save(f"{B}/crop/{r.stem}.jpg", quality=95)
    tr = d[d.holdout == 0].assign(image=lambda x: x.stem + ".jpg")[["image", "presence", "closure", "circularity"]]
    tr.to_csv(f"{B}/train_labels.csv", index=False)
    d.to_csv(f"{B}/split.csv", index=False)
    print(f"train {len(tr)} ({tr.presence.value_counts().to_dict()}) | test {int((d.holdout == 1).sum())}")

def train(kind):
    from dinov2_multihead_classifier import run_lpft_training
    run_lpft_training(image_dir=f"{B}/{kind}", labels_csv=f"{B}/train_labels.csv", save_dir=f"{B}/ckpt_{kind}",
                      batch_size=8, seed=42)

def evaluate():
    import torch
    from dinov2_multihead_classifier import load_trained_model, predict_single, get_device
    from crop_circle import load_cropper, crop_circle
    dev = get_device(); cropper = load_cropper()
    d = pd.read_csv(f"{B}/split.csv", dtype={"stem": str}); te = d[d.holdout == 1].copy()
    te["truth"] = [score012(*t) for t in te[["presence", "closure", "circularity"]].itertuples(index=False)]
    def pick(p): g = {k: max(v, key=v.get) for k, v in p.items()}; return score012(g["presence"], g["closure"], g["circularity"])
    res = {}
    for kind in ("whole", "crop"):
        ck = [f for f in os.listdir(f"{B}/ckpt_{kind}") if f.startswith("final")]
        m, _ = load_trained_model(f"{B}/ckpt_{kind}/{ck[0]}", dev)
        preds = []
        for r in te.itertuples():
            if kind == "whole":
                preds.append(pick(predict_single(m, f"{B}/whole/{r.stem}.jpg", dev, True)))
            else:
                c, _ = crop_circle(cropper, f"{C}/images/{r.stem}.jpg", pad=PAD)
                if c is None:
                    preds.append(0)
                else:
                    p = f"/tmp/stepB_{r.stem}.jpg"; c.save(p); preds.append(pick(predict_single(m, p, dev, True)))
        te[f"pred_{kind}"] = preds
    te.to_csv(f"{B}/test_predictions.csv", index=False)
    y = te.truth.values
    print(f"\n== held-out labelled images: {len(te)} ({te.presence.value_counts().to_dict()})")
    for kind in ("whole", "crop"):
        p = te[f"pred_{kind}"].values; c = te.presence == "circle"
        print(f"{kind:6s} exact {np.mean(p == y):.1%} ({int((p == y).sum())}/{len(y)}) | within one {np.mean(abs(p - y) <= 1):.1%}"
              f" | circles only: exact {np.mean(p[c] == y[c]):.1%} ({int((p[c] == y[c]).sum())}/{int(c.sum())})"
              f" | no-circle images scored 0: {int((p[~c] == 0).sum())}/{int((~c).sum())}")
    print("\ncrop model, rows = Chris's label, cols = prediction\n", pd.crosstab(te.truth, te.pred_crop))
    print("\nwhole model\n", pd.crosstab(te.truth, te.pred_whole))

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "prepare": prepare()
    elif a == "train": train(sys.argv[2])
    elif a == "eval": evaluate()
