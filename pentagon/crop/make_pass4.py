"""
PentagonCrop annotation pass 4 (after production check 3's borderline crop: the tail of an overshooting stroke ran past
the crop edge).  Training images only (holdout = 0); same staging, OWLv2 candidates and review sheets as passes 1-3.

  mined4  from mine_tail.py on the pass-3 detector's crops of every photo never looked at: crops whose edge is crossed
          by ink, reviewed by eye on zoomed sheets (mine/tailz_NN.jpg; the 295 with 1-3 crossings and the 17 DR/PR
          pages with more).  Kept: the pages where the crop cut part of the copy (a stroke, or a whole extra shape),
          plus check 3's borderline photo.  Interviewer "x" marks beside Cuba drawings are not copy marks.

    python pentagon/crop/make_pass4.py
"""
import os, re, subprocess, sys
import numpy as np, pandas as pd, torch
from PIL import Image, ImageOps, ImageDraw, ImageFont
from torchvision.ops import nms
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(os.path.dirname(HERE)))
C = "pentagon/crop"; D = os.path.expanduser("~/Documents/CADAS/Data")
S = "/private/tmp/claude-501/-Users-chrissoria-Documents-CADAS/9b35f697-8be1-4913-b525-42b5d81651e1/scratchpad"
LONG = 1280
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
if (imgs.set == "mined4").any():
    raise SystemExit("pass 4 already staged")

SEL = {"1736439250089": "cut_stroke", "1753279312892": "cut_shape", "1746733394489": "cut_stroke",
       "1743001738451": "cut_mark", "1700402507023": "cut_mark", "1748546030352": "cut_shape",
       "1740144965166": "check3_borderline"}
pp = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem").set_index("stem")
new = pd.DataFrame(dict(stem=list(SEL), src=[pp.path[s] for s in SEL], country=[pp.country[s] for s in SEL], label=list(SEL.values()), set="mined4"))
new = new[~new.stem.isin(imgs.stem) & new.src.map(os.path.exists)].drop_duplicates("stem").reset_index(drop=True)

rows = []
for r in new.itertuples():
    im = Image.open(r.src)
    if not r.src.startswith("pentagon/eval/cadas_scores"): im = ImageOps.exif_transpose(im)
    im = im.convert("RGB"); im.thumbnail((LONG, LONG), Image.Resampling.LANCZOS)
    im.save(f"{C}/images/{r.stem}.jpg", "JPEG", quality=92)
    rows.append(dict(stem=r.stem, set=r.set, split="", label=r.label, country=r.country, w=im.size[0], h=im.size[1], holdout=0))
add = pd.DataFrame(rows); base = len(imgs)
pd.concat([imgs, add], ignore_index=True).to_csv(f"{C}/images.csv", index=False)
print(f"pass 4: {len(add)} images, indices {base}-{base + len(add) - 1} |", add.groupby(["set", "country"]).size().to_dict(), flush=True)

from transformers import Owlv2Processor, Owlv2ForObjectDetection
dev = "mps" if torch.backends.mps.is_available() else "cpu"
MID = "google/owlv2-base-patch16-ensemble"; proc = Owlv2Processor.from_pretrained(MID)
model = Owlv2ForObjectDetection.from_pretrained(MID).to(dev).eval()
Q = ["two overlapping pentagons", "a hand-drawn pentagon", "a pencil drawing of shapes", "a printed geometric figure"]
cand = []
for r in add.itertuples():
    im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
    inp = proc(text=[Q], images=im, return_tensors="pt").to(dev)
    with torch.no_grad(): out = model(**inp)
    side = max(im.size)
    res = proc.image_processor.post_process_object_detection(out, threshold=0.05, target_sizes=torch.tensor([[side, side]]))[0]
    b, s, l = res["boxes"].cpu(), res["scores"].cpu(), res["labels"].cpu()
    if len(b):
        for j, i in enumerate(nms(b, s, 0.4)[:7].tolist(), 1):
            x1, y1, x2, y2 = [float(v) for v in b[i]]
            cand.append(dict(stem=r.stem, cand=j, x1=max(0, x1), y1=max(0, y1), x2=min(r.w, x2), y2=min(r.h, y2), score=round(float(s[i]), 4), query=Q[int(l[i])]))
cand = pd.DataFrame(cand)
pd.concat([pd.read_csv(f"{C}/candidates.csv", dtype={"stem": str}), cand], ignore_index=True).to_csv(f"{C}/candidates.csv", index=False)

from crop_pentagon import load_cropper, detect
det = load_cropper()
COL = ["red", "blue", "green", "magenta", "orange", "cyan", "purple", "brown"]
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34)
small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
os.makedirs(f"{C}/sheets4", exist_ok=True)
for sh in range(0, len(add), 12):
    W = Image.new("RGB", (1600, 1200), "white")
    for k, r in enumerate(add.iloc[sh:sh + 12].itertuples()):
        im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB"); dr = ImageDraw.Draw(im)
        b, l, s = detect(det, im)
        for bb, ll, ss in zip(b, l, s):
            if ss >= 0.3: dr.rectangle([float(v) - (8 if q < 2 else -8) for q, v in enumerate(bb)], outline=(0, 200, 0) if ll == 1 else (230, 0, 0), width=2)
        for c in cand[cand.stem == r.stem].itertuples():
            dr.rectangle([c.x1, c.y1, c.x2, c.y2], outline=COL[(c.cand - 1) % 8], width=4)
            dr.text((c.x1 + 6, c.y1 + 2), str(c.cand), fill=COL[(c.cand - 1) % 8], font=font)
        im.thumbnail((396, 370)); x, y = (k % 4) * 400, (k // 4) * 400
        W.paste(im, (x, y + 28)); ImageDraw.Draw(W).text((x + 4, y + 2), f"#{base + sh + k} {r.country} {r.set} {r.label}", fill="black", font=small)
    W.save(f"{C}/sheets4/sheet4_{sh // 12:03d}.jpg", quality=85)
print("sheets:", (len(add) + 11) // 12)
