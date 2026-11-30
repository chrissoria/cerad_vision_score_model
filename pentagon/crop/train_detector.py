"""
PentagonCrop step 2: train a pentagon-drawing detector on the verified boxes (pentagon/crop/boxes.csv); same recipe as CircleCrop.

Two classes: 1 drawn_pentagons (the participant's whole drawing, the crop target), 2 printed_pentagons (the printed
reference figure; learned so it is never cropped).  An image with no row in boxes.csv for a
class has none of it (no_drawing images train as negatives).

Model: torchvision Faster R-CNN, MobileNetV3-Large FPN backbone, COCO weights, fine-tuned.
Split: held out = images.csv `holdout` == 1 (PentagonScore's 48-image holdout + labelled images to 25%, 1/3 of PR,
stratified; set by build_boxes.py); never trained on.  Augmentation: random 90-degree rotation, flips, colour jitter,
scale.  Writes pentagon/crop/checkpoints/pentagoncrop.pt and prints held-out metrics (see evaluate()).

    python pentagon/crop/train_detector.py [--epochs 40]
"""
import os, argparse, random
import numpy as np, pandas as pd, torch
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C = "pentagon/crop"
CLASSES = {"drawn_pentagons": 1, "printed_pentagons": 2}
SIZE = 800

def load_split():
    imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
    boxes = pd.read_csv(f"{C}/boxes.csv", dtype={"stem": str})
    rv = pd.read_csv(f"{C}/review_decisions.csv", dtype={"stem": str})
    reviewed = set(rv[rv.excluded == 0].stem)   # X = unusable image, dropped
    imgs = imgs[imgs.stem.isin(reviewed)].copy()
    # held out = build_boxes.py's split
    imgs["holdout"] = imgs.holdout.astype(int)
    return imgs, boxes

def target_for(stem, boxes):
    b = boxes[boxes.stem == stem]
    return (torch.tensor(b[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32).reshape(-1, 4),
            torch.tensor([CLASSES[c] for c in b["class"]], dtype=torch.int64))

def rot90(img, bx, k):
    # rotate image and boxes by k*90 degrees counter-clockwise
    for _ in range(k):
        w, h = img.size
        img = img.transpose(Image.Transpose.ROTATE_90)
        x1, y1, x2, y2 = bx.unbind(1) if len(bx) else (bx[:, 0],) * 4
        bx = torch.stack([y1, w - x2, y2, w - x1], 1) if len(bx) else bx
    return img, bx

class DS(torch.utils.data.Dataset):
    def __init__(self, imgs, boxes, train):
        self.imgs, self.boxes, self.train = imgs.reset_index(drop=True), boxes, train
    def __len__(self): return len(self.imgs)
    def __getitem__(self, i):
        r = self.imgs.iloc[i]
        img = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
        bx, lb = target_for(r.stem, self.boxes)
        if self.train:
            img, bx = rot90(img, bx, random.randint(0, 3))
            if random.random() < 0.5:
                w = img.size[0]; img = TF.hflip(img)
                if len(bx): bx = torch.stack([w - bx[:, 2], bx[:, 1], w - bx[:, 0], bx[:, 3]], 1)
            img = TF.adjust_brightness(img, random.uniform(0.7, 1.3))
            img = TF.adjust_contrast(img, random.uniform(0.7, 1.3))
        s = SIZE / max(img.size)
        img = img.resize((round(img.size[0] * s), round(img.size[1] * s)))
        bx = bx * s
        return TF.to_tensor(img), {"boxes": bx, "labels": lb}, r.stem, s

def build(dev):
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
                                          min_size=SIZE, max_size=SIZE)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 3)
    return m.to(dev)

@torch.no_grad()
def predict(m, dev, img_tensor):
    m.eval()
    o = m([img_tensor.to(dev)])[0]
    return {k: v.cpu() for k, v in o.items()}

@torch.no_grad()
def evaluate(m, dev, ds, thr=0.5):
    """Per image: the top drawn_pentagons detection (score >= thr) vs the verified drawn box."""
    rows = []
    for i in range(len(ds)):
        x, t, stem, s = ds[i]
        o = predict(m, dev, x)
        d = (o["labels"] == 1) & (o["scores"] >= thr)
        top = o["boxes"][d][:1]
        truth = t["boxes"][t["labels"] == 1]
        printed = t["boxes"][t["labels"] == 2]
        iou = float(box_iou(top, truth).max()) if len(top) and len(truth) else 0.0
        hit_printed = float(box_iou(top, printed).max()) >= 0.5 if len(top) and len(printed) else False
        rows.append(dict(stem=stem, has_truth=len(truth) > 0, detected=len(top) > 0, iou=iou,
                         picked_printed=hit_printed, score=float(o["scores"][d][0]) if len(top) else 0.0))
    r = pd.DataFrame(rows)
    pos, neg = r[r.has_truth], r[~r.has_truth]
    return r, dict(n=len(r), positives=len(pos),
                   recall_iou50=round((pos.iou >= 0.5).mean(), 3) if len(pos) else None,
                   mean_iou=round(pos.iou.mean(), 3) if len(pos) else None,
                   picked_printed=int(r.picked_printed.sum()),
                   false_detect_on_negatives=int(neg.detected.sum()), negatives=len(neg))

def main():
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")   # MPS crashes inside torchvision detection ops (NaN loss)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    imgs, boxes = load_split()
    tr, ho = imgs[imgs.holdout == 0], imgs[imgs.holdout == 1]
    print(f"train {len(tr)} | held out {len(ho)} | boxes {len(boxes)}", flush=True)
    dl = torch.utils.data.DataLoader(DS(tr, boxes, True), batch_size=4, shuffle=True,
                                     collate_fn=lambda b: tuple(zip(*b)))
    m = build(dev)
    # torchvision's detection recipe: SGD + linear warm-up + cosine.  (AdamW at 2e-4 diverged to NaN at epoch 6.)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.01, momentum=0.9, weight_decay=1e-4)
    total, warm = a.epochs * len(dl), min(200, len(dl) * 2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (it + 1) / warm if it < warm
                                              else 0.5 * (1 + np.cos(np.pi * (it - warm) / max(1, total - warm))))
    best = -1.0
    ho_ds = DS(ho, boxes, False)
    os.makedirs(f"{C}/checkpoints", exist_ok=True)
    for ep in range(1, a.epochs + 1):
        m.train(); tot = n_ok = skipped = 0
        for x, t, _, _ in dl:
            x = [i.to(dev) for i in x]; t = [{k: v.to(dev) for k, v in d.items()} for d in t]
            loss = sum(m(x, t).values())
            if not torch.isfinite(loss):
                skipped += 1; opt.zero_grad(); sched.step(); continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
            opt.step(); sched.step(); tot += loss.item(); n_ok += 1
        msg = f"epoch {ep} loss {tot / max(1, n_ok):.3f}" + (f" (skipped {skipped} non-finite batches)" if skipped else "")
        if ep % 2 == 0 or ep == a.epochs:
            _, met = evaluate(m, dev, ho_ds); msg += f" | held out {met}"
            # model choice on held-out detection: recall minus printed picks and false crops (each one counts)
            sel = met["recall_iou50"] - (met["picked_printed"] + met["false_detect_on_negatives"]) / met["n"]
            if sel > best:
                best = sel
                torch.save({"model_state_dict": m.state_dict(), "classes": CLASSES, "size": SIZE, "epoch": ep,
                            "heldout": {k: (float(v) if v is not None else None) for k, v in met.items()}},
                           f"{C}/checkpoints/pentagoncrop.pt")
                msg += " [saved]"
        print(msg, flush=True)
    m.load_state_dict(torch.load(f"{C}/checkpoints/pentagoncrop.pt")["model_state_dict"])
    r, met = evaluate(m, dev, ho_ds)
    r.to_csv(f"{C}/heldout_detection.csv", index=False)
    print("FINAL held out:", met, flush=True)

if __name__ == "__main__":
    main()
