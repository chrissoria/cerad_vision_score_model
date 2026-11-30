"""PentagonCrop method step 7 (as for CircleCrop): does contrast enhancement help the cropper?
Runs the held-out images through crop_pentagon() unchanged, with a mild linear stretch, and with CLAHE (clip 2 and 4)
on the lightness channel, and reports recall at IoU >= 0.5, printed picked, false crops.
    python pentagon/crop/contrast_check.py   -> pentagon/crop/contrast_check.csv
"""
import os, sys
import numpy as np, pandas as pd, torch, cv2
from PIL import Image, ImageOps
from torchvision.ops import box_iou
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.chdir(os.path.dirname(os.path.dirname(HERE)))
from crop_pentagon import load_cropper, crop_pentagon

def stretch(im):
    return ImageOps.autocontrast(im, cutoff=1)

def clahe(clip):
    def f(im):
        lab = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
    return f

C = "pentagon/crop"
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
rv = pd.read_csv(f"{C}/review_decisions.csv", dtype={"stem": str})
ho = imgs[(imgs.holdout == 1) & imgs.stem.isin(rv[rv.excluded == 0].stem)]
boxes = pd.read_csv(f"{C}/boxes.csv", dtype={"stem": str})
m = load_cropper()
out = []
for name, fn in [("none", None), ("stretch", stretch), ("clahe2", clahe(2.0)), ("clahe4", clahe(4.0))]:
    hit = pp = fc = npos = nneg = 0
    for r in ho.itertuples():
        im = ImageOps.exif_transpose(Image.open(f"{C}/images/{r.stem}.jpg")).convert("RGB")
        if fn: im = fn(im)
        crop, meta = crop_pentagon(m, im)
        t = boxes[boxes.stem == r.stem]
        tb = lambda c: torch.tensor(t[t["class"] == c][["x1", "y1", "x2", "y2"]].values, dtype=torch.float32).reshape(-1, 4)
        d, p = tb("drawn_pentagons"), tb("printed_pentagons")
        pb = torch.tensor([meta["box"]], dtype=torch.float32) if meta["box"] is not None else None
        if len(d):
            npos += 1
            hit += int(pb is not None and float(box_iou(pb, d).max()) >= 0.5)
        else:
            nneg += 1; fc += int(crop is not None)
        pp += int(pb is not None and len(p) > 0 and float(box_iou(pb, p).max()) >= 0.5)
    out.append(dict(variant=name, found=hit, of=npos, recall=round(hit / npos, 3), printed_picked=pp, false_crops=fc, negatives=nneg))
    print(out[-1], flush=True)
pd.DataFrame(out).to_csv(f"{C}/contrast_check.csv", index=False)
