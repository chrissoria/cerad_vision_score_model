"""
CircleCrop step 1: stage the annotation images and propose candidate circle boxes.

Images
  bench      every image in circle/train_data.csv and circle/test_data.csv (Chris's labels)
  fullsheet  a fixed-seed sample of photos that show the whole sheet (all four figures):
             Cuba copy/recall (c_72_4_pic / c_79_4_pic) and DR/PR participants with no circle
             photo (their _4 photo), from each country's cog_merged.dta

Each image is staged upright (EXIF transpose), long side 1280 px, to circle/crop/images/<stem>.jpg;
all boxes are in that frame.  Candidates: OWLv2 zero-shot detections for circle-like queries, after
NMS.  Writes circle/crop/candidates.csv and numbered overlay sheets circle/crop/sheets/sheet_NNN.jpg
(12 images per sheet) for visual verification.

    python circle/crop/make_candidates.py
"""
import os, re, sys
import numpy as np, pandas as pd, torch
from PIL import Image, ImageOps, ImageDraw, ImageFont
from torchvision.ops import nms

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
C = "circle/crop"
D = os.path.expanduser("~/Documents/CADAS/Data")
DRIVE = "/Users/chrissoria/Google Drive/other computers/My Laptop (1)/documents/cadas/data/CADAS data upload"
LONG = 1280
for sub in ("images", "sheets"):
    os.makedirs(f"{C}/{sub}", exist_ok=True)

def key(s):
    m = re.search(r"(\d{10,})", str(s)); return m.group(1) if m else None

# ---------------------------------------------------------------- image list
rows = []
for split, f in [("train", "circle/train_data.csv"), ("test", "circle/test_data.csv")]:
    d = pd.read_csv(f)
    for r in d.itertuples():
        rows.append(dict(stem=key(r.image), source=r.image, set="bench", split=split, presence=r.presence,
                         country="CU" if "/Cuba/" in r.image else "DR"))
bench_stems = {r["stem"] for r in rows}

rng = np.random.default_rng(20261128)
def sample(country, out_dir, folder, items, n):
    d = pd.read_stata(f"{D}/{out_dir}/cog_merged.dta", convert_categoricals=False,
                      columns=["pid"] + [f"c_{i}_{j}_pic" for i in (72, 79) for j in (1, 4)])
    files = {key(f): f for f in os.listdir(f"{DRIVE}/{folder}/All_Image_Files") if key(f)}
    pool = []
    for i in items:
        own = d[f"c_{i}_1_pic"].map(key)
        s = d[f"c_{i}_4_pic"].map(key)
        s = s[own.isna() & s.notna()] if country != "CU" else s.dropna()
        pool += [(k, f"c_{i}_4_pic") for k in s if k in files and k not in bench_stems]
    pool = list(dict.fromkeys(pool))
    pick = rng.permutation(len(pool))[:n]
    return [dict(stem=pool[p][0], source=f"{DRIVE}/{folder}/All_Image_Files/{files[pool[p][0]]}", set="fullsheet",
                 split="", presence="", country=country, field=pool[p][1]) for p in pick]
rows += sample("CU", "CUBA_out", "Cuba", (72, 79), 100)
rows += sample("DR", "DR_out", "Rep Dom", (72, 79), 60)
rows += sample("PR", "PR_out", "Puerto_Rico", (72, 79), 40)
imgs = pd.DataFrame(rows).dropna(subset=["stem"]).drop_duplicates("stem").reset_index(drop=True)

# ---------------------------------------------------------------- stage
def stage(r):
    dst = f"{C}/images/{r.stem}.jpg"
    if not os.path.exists(dst):
        im = ImageOps.exif_transpose(Image.open(r.source)).convert("RGB")
        im.thumbnail((LONG, LONG), Image.Resampling.LANCZOS)
        im.save(dst, "JPEG", quality=92)
    return Image.open(dst).size
sizes = [stage(r) for r in imgs.itertuples()]
imgs["w"] = [s[0] for s in sizes]; imgs["h"] = [s[1] for s in sizes]
imgs.drop(columns=["source"]).to_csv(f"{C}/images.csv", index=False)
print(imgs.groupby(["set", "country"]).size().to_string(), flush=True)

# ---------------------------------------------------------------- OWLv2 candidates
from transformers import Owlv2Processor, Owlv2ForObjectDetection
dev = "mps" if torch.backends.mps.is_available() else "cpu"
MID = "google/owlv2-base-patch16-ensemble"
proc = Owlv2Processor.from_pretrained(MID)
model = Owlv2ForObjectDetection.from_pretrained(MID).to(dev).eval()
QUERIES = ["a hand-drawn circle", "a circle drawn in pen", "a printed black circle", "an oval"]

cand = []
for k, r in enumerate(imgs.itertuples(), 1):
    im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
    inp = proc(text=[QUERIES], images=im, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp)
    # OWLv2 pads to a square: boxes are relative to the padded square of side max(w,h)
    side = max(im.size)
    res = proc.image_processor.post_process_object_detection(out, threshold=0.05, target_sizes=torch.tensor([[side, side]]))[0]
    b, s, l = res["boxes"].cpu(), res["scores"].cpu(), res["labels"].cpu()
    if len(b):
        keep = nms(b, s, 0.4)[:8]
        for j, i in enumerate(keep.tolist(), 1):
            x1, y1, x2, y2 = [float(v) for v in b[i]]
            cand.append(dict(stem=r.stem, cand=j, x1=max(0, x1), y1=max(0, y1), x2=min(r.w, x2), y2=min(r.h, y2),
                             score=round(float(s[i]), 4), query=QUERIES[int(l[i])]))
    if k % 50 == 0:
        print(f"  candidates {k}/{len(imgs)}", flush=True)
cand = pd.DataFrame(cand)
cand.to_csv(f"{C}/candidates.csv", index=False)
print("candidates:", len(cand), "| images with none:", len(set(imgs.stem) - set(cand.stem)), flush=True)

# ---------------------------------------------------------------- overlay sheets
COLORS = ["red", "blue", "green", "magenta", "orange", "cyan", "purple", "brown"]
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
except Exception:
    font = small = ImageFont.load_default()
T = 400
for sh in range(0, len(imgs), 12):
    W = Image.new("RGB", (4 * T, 3 * T), "white")
    for k, r in enumerate(imgs.iloc[sh:sh + 12].itertuples()):
        im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
        dr = ImageDraw.Draw(im)
        for c in cand[cand.stem == r.stem].itertuples():
            col = COLORS[(c.cand - 1) % len(COLORS)]
            dr.rectangle([c.x1, c.y1, c.x2, c.y2], outline=col, width=6)
            dr.text((c.x1 + 6, c.y1 + 2), str(c.cand), fill=col, font=font)
        im.thumbnail((T - 4, T - 30))
        x, y = (k % 4) * T, (k // 4) * T
        W.paste(im, (x, y + 28))
        ImageDraw.Draw(W).text((x + 4, y + 2), f"#{sh + k} {r.stem} {r.country} {r.presence or r.set}", fill="black", font=small)
    W.save(f"{C}/sheets/sheet_{sh // 12:03d}.jpg", quality=85)
print("sheets:", (len(imgs) + 11) // 12, flush=True)
