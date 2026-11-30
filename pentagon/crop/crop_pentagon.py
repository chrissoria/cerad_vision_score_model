"""
PentagonCrop: find the participant's pentagon drawing in a CADAS photo and crop it (same method as CircleCrop).

    from pentagon.crop.crop_pentagon import load_cropper, crop_pentagon
    m = load_cropper()
    crop, meta = crop_pentagon(m, "photo.jpg")      # crop is a PIL image, or None when no drawing is found

Rule: the highest-scoring drawn_pentagons detection (score >= thr) that does not sit on a printed_pentagons
detection (IoU < 0.3); with refine=True (default) a printed detection lying on the same spot as a higher-scoring drawn
one (IoU >= 0.5) is dropped as a double label, and the chosen box grows to the union of the confident drawn boxes
that touch it; padded by `pad` of its size on every side; the part of any printed-figure detection that
falls inside the crop but outside the drawn box is painted white (the reference is removed; the participant's
own marks are never painted over).  Detection runs on the upright photo (EXIF transpose) resized to long side
1280, as in training; the crop is cut from the full-resolution upright photo.

CLI:  python pentagon/crop/crop_pentagon.py IMAGE_OR_DIR OUT_DIR   -> crops + crops.csv
"""
import os, sys
import torch
from PIL import Image, ImageOps, ImageDraw
import torchvision.transforms.functional as TF
from torchvision.ops import box_iou

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_detector import build, SIZE

CKPT = os.path.join(HERE, "checkpoints", "pentagoncrop.pt")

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

def crop_pentagon(m, image, thr=0.5, pad=0.15, mask_printed=True, refine=True, spread=False):
    img = image if isinstance(image, Image.Image) else Image.open(image)
    img = ImageOps.exif_transpose(img).convert("RGB")
    view = img.copy(); view.thumbnail((1280, 1280))            # detection frame, as in training
    b, l, s = detect(m, view)
    k = view.size[0] / img.size[0]
    b = b / k                                                   # back to full resolution
    dm = (l == 1) & (s >= thr)
    pm = (l == 2) & (s >= thr)
    if refine and dm.any() and pm.any():     # one figure, two labels: a printed box on the same spot as a
        same = box_iou(b[pm], b[dm]) >= 0.5   # higher-scoring drawn box is that drawing, not the reference
        beats = s[dm][None, :] > s[pm][:, None]
        pm[torch.where(pm)[0][(same & beats).any(1)]] = False
    printed = b[pm]
    drawn = [(bb, ss) for bb, ss in zip(b[dm], s[dm])
             if len(printed) == 0 or float(box_iou(bb[None], printed).max()) < 0.3]
    meta = dict(n_drawn=len(drawn), n_printed=len(printed), score=None, box=None)
    if not drawn:
        return None, meta
    bb, ss = max(drawn, key=lambda t: float(t[1]))
    x1, y1, x2, y2 = [float(v) for v in bb]
    if refine:                               # a drawing boxed in parts: take the union of the confident drawn
        grew = True                          # boxes that touch the chosen one (each pentagon is sometimes its own box);
                                             # spread=True: every confident drawn box (a copy spread over the page)
        while grew:
            grew = False
            for o, _ in drawn:
                ox1, oy1, ox2, oy2 = [float(v) for v in o]
                if (spread or (ox1 < x2 and ox2 > x1 and oy1 < y2 and oy2 > y1)) and \
                   (ox1 < x1 - 1 or oy1 < y1 - 1 or ox2 > x2 + 1 or oy2 > y2 + 1):
                    x1, y1, x2, y2 = min(x1, ox1), min(y1, oy1), max(x2, ox2), max(y2, oy2); grew = True
    w, h = x2 - x1, y2 - y1
    X1, Y1 = max(0, x1 - pad * w), max(0, y1 - pad * h)
    X2, Y2 = min(img.size[0], x2 + pad * w), min(img.size[1], y2 + pad * h)
    crop = img.crop((int(X1), int(Y1), int(X2), int(Y2)))
    if mask_printed and len(printed):
        mask = Image.new("L", crop.size, 0); d = ImageDraw.Draw(mask)
        for p in printed:
            px1, py1, px2, py2 = [float(v) for v in p]
            if px2 > X1 and px1 < X2 and py2 > Y1 and py1 < Y2:
                d.rectangle([px1 - X1, py1 - Y1, px2 - X1, py2 - Y1], fill=255)
        d.rectangle([x1 - X1, y1 - Y1, x2 - X1, y2 - Y1], fill=0)     # never paint over the drawing itself
        crop.paste((255, 255, 255), mask=mask)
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
            c, meta = crop_pentagon(m, f)
            if c is not None:
                c.save(os.path.join(out, os.path.basename(f)), quality=95)
            w.writerow([os.path.basename(f), int(c is not None), meta["score"], meta["box"], meta["n_drawn"], meta["n_printed"]])
