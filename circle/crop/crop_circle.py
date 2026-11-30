"""
CircleCrop: find the participant's hand-drawn circle in a CADAS photo and crop it.

    from circle.crop.crop_circle import load_cropper, crop_circle
    m = load_cropper()
    crop, meta = crop_circle(m, "photo.jpg")      # crop is a PIL image, or None when no drawn circle

Rule: the highest-scoring drawn_circle detection (score >= thr) that does not sit on a printed_circle
detection (IoU < 0.3); padded by `pad` of its size on every side; any printed-circle detection that
falls inside the crop is painted white (the reference is removed, not just avoided).  Detection runs
on the upright photo (EXIF transpose) resized to long side 1280, as in training; the crop is cut from
the full-resolution upright photo.

CLI:  python circle/crop/crop_circle.py IMAGE_OR_DIR OUT_DIR   -> crops + crops.csv
"""
import os, sys
import torch
from PIL import Image, ImageOps, ImageDraw
import torchvision.transforms.functional as TF
from torchvision.ops import box_iou

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_detector import build, SIZE

CKPT = os.path.join(HERE, "checkpoints", "circlecrop.pt")
# padding for scoring with CircleScore v2.0 (trained on whole pages): on held-out labelled circles pad 0.15 ->
# 27% exact vs Chris's 0-2 label, 0.5 -> 27%, 1.0 -> 53%, 2.0 -> 71% (100% within one), 3.0/4.0 -> 67%.
# Use the default 0.15 for a tight crop; SCORE_PAD only when feeding the old whole-page v2.0 model.
# The production scorer (ckpt_circlescore_crop, score_cadas_crop.py) is trained on and fed pad 0.5 crops.
SCORE_PAD = 2.0

def load_cropper(ckpt=CKPT, device=None):
    dev = device or torch.device("cpu")   # MPS is unreliable for torchvision detection
    m = build(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev)["model_state_dict"])
    m.eval(); m._dev = dev
    return m

@torch.no_grad()
def detect(m, img):
    """img: upright PIL image (any size). Returns boxes in img's own pixel frame."""
    s = SIZE / max(img.size)
    x = TF.to_tensor(img.resize((round(img.size[0] * s), round(img.size[1] * s)))).to(m._dev)
    o = m([x])[0]
    return o["boxes"].cpu() / s, o["labels"].cpu(), o["scores"].cpu()

def crop_circle(m, image, thr=0.5, pad=0.15, mask_printed=True):
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = ImageOps.exif_transpose(img).convert("RGB")
    view = img.copy(); view.thumbnail((1280, 1280))            # detection frame, as in training
    b, l, s = detect(m, view)
    k = view.size[0] / img.size[0]
    b = b / k                                                   # back to full resolution
    printed = b[(l == 2) & (s >= thr)]
    drawn = [(bb, ss) for bb, ll, ss in zip(b, l, s) if ll == 1 and ss >= thr
             and (len(printed) == 0 or float(box_iou(bb[None], printed).max()) < 0.3)]
    meta = dict(n_drawn=len(drawn), n_printed=len(printed), score=None, box=None)
    if not drawn:
        return None, meta
    bb, ss = max(drawn, key=lambda t: float(t[1]))
    x1, y1, x2, y2 = [float(v) for v in bb]
    w, h = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - pad * w), max(0, y1 - pad * h)
    X2, Y2 = min(img.size[0], x2 + pad * w), min(img.size[1], y2 + pad * h)
    crop = img.crop((int(X1), int(Y1), int(X2), int(Y2)))
    if mask_printed and len(printed):
        d = ImageDraw.Draw(crop)
        for p in printed:
            px1, py1, px2, py2 = [float(v) for v in p]
            if px2 > X1 and px1 < X2 and py2 > Y1 and py1 < Y2:
                d.rectangle([px1 - X1, py1 - Y1, px2 - X1, py2 - Y1], fill="white")
    meta.update(score=round(float(ss), 4), box=[round(v, 1) for v in (x1, y1, x2, y2)])
    return crop, meta

if __name__ == "__main__":
    import csv, glob
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "*.jpg"))) if os.path.isdir(src) else [src]
    m = load_cropper()
    with open(os.path.join(out, "crops.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "cropped", "score", "box", "n_drawn", "n_printed"])
        for f in files:
            c, meta = crop_circle(m, f)
            if c is not None:
                c.save(os.path.join(out, os.path.basename(f)), quality=95)
            w.writerow([os.path.basename(f), int(c is not None), meta["score"], meta["box"], meta["n_drawn"], meta["n_printed"]])
