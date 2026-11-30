"""
PentagonCrop annotation pass 3 (after production check 2 found two partial crops of copies spread over the page).
Training images only (holdout = 0); same staging, OWLv2 candidates and review sheets as passes 1 and 2.

  mined3  from mine_spread.py on the pass-2 detector's detections of every CADAS photo (photos never looked at):
          pages where another drawn detection lies apart from the chosen box (spread copies, and false detections on
          text or other figures), unseen pages with no crop at all, and the two check-2 wrong crops.
  (A crop rule that joins every confident drawn box was tried on these candidates first and rejected: it took in
  sentence text, the CI field and other figures' drawings.)

    python pentagon/crop/make_pass3.py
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
if (imgs.set == "mined3").any():
    raise SystemExit("pass 3 already staged")

# pass 3: spread-copy candidates, unseen photos with no crop (mine_spread.py) + production check 2's two wrong crops
sp = pd.read_csv(f"{C}/mine/spread_candidates.csv", dtype={"stem": str}).assign(label=lambda d: d.why)
nc = pd.read_csv(f"{C}/mine/nocrop_unseen.csv", dtype={"stem": str}).assign(label="no_crop")
p2 = pd.DataFrame(dict(stem=["1717437911339", "1706028123338"], label="check2_wrong"))
pp = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem").set_index("stem")
sel = pd.concat([sp[["stem", "label"]], nc[["stem", "label"]], p2], ignore_index=True)
new = pd.DataFrame(dict(stem=sel.stem, src=sel.stem.map(pp.path), country=sel.stem.map(pp.country), label=sel.label, set="mined3"))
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
print(f"pass 3: {len(add)} images, indices {base}-{base + len(add) - 1} |", add.groupby(["set", "country"]).size().to_dict(), flush=True)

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
os.makedirs(f"{C}/sheets3", exist_ok=True)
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
    W.save(f"{C}/sheets3/sheet3_{sh // 12:03d}.jpg", quality=85)
print("sheets:", (len(add) + 11) // 12)
