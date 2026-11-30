"""
PentagonCrop step 1: stage the annotation images and propose candidate boxes (same method as CircleCrop).

Images
  bench  every labelled pentagon image (pentagon/train_data.csv, test_data.csv, holdout_expanded_v1.csv) whose file
         exists: Cuba and DR
  pr     a fixed-seed sample of Puerto Rico pentagon photos (pent_pic in PR_out/cog_merged.dta), never labelled

Each image is staged upright (EXIF transpose), long side <= 1280, to pentagon/crop/images/<stem>.jpg; all boxes are
in that frame.  The 1024 px upright copies already staged by score_cadas_pentagons.py are reused when present (the
Drive mount can stall).  Candidates: OWLv2 zero-shot detections after NMS (the target is the participant's whole drawing,
usually two shapes; review can take the union of candidates).
Writes pentagon/crop/candidates.csv and numbered overlay sheets pentagon/crop/sheets/sheet_NNN.jpg (12 per sheet).

    python pentagon/crop/make_candidates.py [--only N]
"""
import os, re, sys, argparse
import numpy as np, pandas as pd, torch
from PIL import Image, ImageOps, ImageDraw, ImageFont
from torchvision.ops import nms

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
C = "pentagon/crop"
D = os.path.expanduser("~/Documents/CADAS/Data")
DRIVE = "/Users/chrissoria/Google Drive/other computers/My Laptop (1)/documents/cadas/data/CADAS data upload"
STAGED = "pentagon/eval/cadas_scores/images"
RCLONE = os.path.expanduser("~/cadas_sync_staging/pentagon")   # rclone copies of photos the Drive mount stalled on
LONG = 1280
N_PR = 80
for sub in ("images", "sheets"):
    os.makedirs(f"{C}/{sub}", exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--only", type=int, default=0); a = ap.parse_args()

def key(s):
    m = re.search(r"(\d{10,})", str(s)); return m.group(1) if m else None
def stem_of(fn):
    return key(fn) or os.path.splitext(os.path.basename(str(fn)))[0]

# ---------------------------------------------------------------- image list
rows = []
for split, f in [("train", "train_data.csv"), ("test", "test_data.csv"), ("holdout_expanded", "holdout_expanded_v1.csv")]:
    d = pd.read_csv(f"pentagon/{f}", dtype=str)
    for r in d.itertuples():
        if not os.path.exists(r.image):
            continue
        rows.append(dict(stem=stem_of(r.filename), source=r.image, set="bench", split=split,
                         label=r.drawing_present, country="CU" if "/Cuba/" in r.image else "DR"))
bench = pd.DataFrame(rows).drop_duplicates("stem")
rng = np.random.default_rng(20261129)
d = pd.read_stata(f"{D}/PR_out/cog_merged.dta", columns=["pid", "pent_pic"], convert_categoricals=False)
files = {key(f): f for f in os.listdir(f"{DRIVE}/Puerto_Rico/All_Image_Files") if key(f)}
pool = sorted({k for k in d.pent_pic.map(key).dropna() if k in files})
pick = [pool[i] for i in rng.permutation(len(pool))[:N_PR]]
pr = pd.DataFrame([dict(stem=k, source=f"{DRIVE}/Puerto_Rico/All_Image_Files/{files[k]}", set="pr", split="",
                        label="", country="PR") for k in pick])
imgs = pd.concat([bench, pr], ignore_index=True).drop_duplicates("stem").reset_index(drop=True)
if a.only:
    imgs = imgs.sample(a.only, random_state=1).reset_index(drop=True)

# ---------------------------------------------------------------- stage
def stage(r):
    dst = f"{C}/images/{r.stem}.jpg"
    if not os.path.exists(dst):
        # the mount stalls: prefer the staged upright copy, then an rclone copy (RCLONE), then the mount
        rc = f"{RCLONE}/{os.path.basename(r.source)}"
        src = f"{STAGED}/{r.stem}.jpg" if os.path.exists(f"{STAGED}/{r.stem}.jpg") else (rc if os.path.exists(rc) else r.source)
        im = Image.open(src) if src.startswith(STAGED) else ImageOps.exif_transpose(Image.open(src))
        im = im.convert("RGB"); im.thumbnail((LONG, LONG), Image.Resampling.LANCZOS)
        im.save(dst, "JPEG", quality=92)
    return Image.open(dst).size
sizes = []
for k, r in enumerate(imgs.itertuples(), 1):
    sizes.append(stage(r))
    if k % 100 == 0: print(f"  staged {k}/{len(imgs)}", flush=True)
imgs["w"] = [s[0] for s in sizes]; imgs["h"] = [s[1] for s in sizes]
imgs.drop(columns=["source"]).to_csv(f"{C}/images{'_try' if a.only else ''}.csv", index=False)
print(imgs.groupby(["set", "country"]).size().to_string(), flush=True)

# ---------------------------------------------------------------- OWLv2 candidates
from transformers import Owlv2Processor, Owlv2ForObjectDetection
dev = "mps" if torch.backends.mps.is_available() else "cpu"
MID = "google/owlv2-base-patch16-ensemble"
proc = Owlv2Processor.from_pretrained(MID)
model = Owlv2ForObjectDetection.from_pretrained(MID).to(dev).eval()
QUERIES = ["two overlapping pentagons", "a hand-drawn pentagon", "a pencil drawing of shapes", "a printed geometric figure"]

cand = []
for k, r in enumerate(imgs.itertuples(), 1):
    im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
    inp = proc(text=[QUERIES], images=im, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp)
    side = max(im.size)   # OWLv2 pads to a square
    res = proc.image_processor.post_process_object_detection(out, threshold=0.05, target_sizes=torch.tensor([[side, side]]))[0]
    b, s, l = res["boxes"].cpu(), res["scores"].cpu(), res["labels"].cpu()
    j = 0
    if len(b):
        keep = nms(b, s, 0.4)[:7]
        for i in keep.tolist():
            j += 1
            x1, y1, x2, y2 = [float(v) for v in b[i]]
            cand.append(dict(stem=r.stem, cand=j, x1=max(0, x1), y1=max(0, y1), x2=min(r.w, x2), y2=min(r.h, y2),
                             score=round(float(s[i]), 4), query=QUERIES[int(l[i])]))
    if k % 50 == 0:
        print(f"  candidates {k}/{len(imgs)}", flush=True)
cand = pd.DataFrame(cand)
cand.to_csv(f"{C}/candidates{'_try' if a.only else ''}.csv", index=False)
print("candidates:", len(cand), "| images with none:", len(set(imgs.stem) - set(cand.stem)), flush=True)

# ---------------------------------------------------------------- overlay sheets
COLORS = ["red", "blue", "green", "magenta", "orange", "cyan", "purple", "brown"]
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34)
small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
T = 400
out_dir = f"{C}/sheets{'_try' if a.only else ''}"; os.makedirs(out_dir, exist_ok=True)
for sh in range(0, len(imgs), 12):
    W = Image.new("RGB", (4 * T, 3 * T), "white")
    for k, r in enumerate(imgs.iloc[sh:sh + 12].itertuples()):
        im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
        dr = ImageDraw.Draw(im)
        for c in cand[cand.stem == r.stem].itertuples() if len(cand) else []:
            col = COLORS[(c.cand - 1) % len(COLORS)]
            dr.rectangle([c.x1, c.y1, c.x2, c.y2], outline=col, width=5)
            dr.text((c.x1 + 6, c.y1 + 2), str(c.cand), fill=col, font=font)
        im.thumbnail((T - 4, T - 30))
        x, y = (k % 4) * T, (k // 4) * T
        W.paste(im, (x, y + 28))
        ImageDraw.Draw(W).text((x + 4, y + 2), f"#{sh + k} {r.country} {r.label or r.set}", fill="black", font=small)
    W.save(f"{out_dir}/sheet_{sh // 12:03d}.jpg", quality=85)
print("sheets:", (len(imgs) + 11) // 12, flush=True)
