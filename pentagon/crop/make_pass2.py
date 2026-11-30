"""
PentagonCrop annotation pass 2 (after the first fresh-photo check found photo types the first set lacked).
Training images only (holdout = 0); same staging, OWLv2 candidates and review sheets as make_candidates.py.

  mined   CADAS pentagon photos the full run flagged as unusual (mine/candidates.csv, from mine_sheets.py: DR/PR with
          no printed figure found, Cuba with a printed figure found, DR/PR the cropper declined) + the two first
          fresh-check wrong crops (DR diamond-item page, Cuba photo through a plastic sleeve)
  items   other test pages, the kind that get saved in the pentagon field: DR and PR photos of the diamond (c_72_2),
          rectangles (c_72_3) and cube (c_72_4) items and the symbol-cancellation sheet (symb_pic), fixed seed;
          fetched with rclone (the Drive mount stalls)

Appends to images.csv (indices continue after pass 1) and candidates.csv; writes sheets2/sheet2_NNN.jpg with the OWLv2
candidates numbered and the current detector's detections as thin frames (green drawn / red printed) for reference.

    python pentagon/crop/make_pass2.py
"""
import os, re, subprocess, sys
import numpy as np, pandas as pd, torch
from PIL import Image, ImageOps, ImageDraw, ImageFont
from torchvision.ops import nms
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(os.path.dirname(HERE)))
C = "pentagon/crop"; D = os.path.expanduser("~/Documents/CADAS/Data")
ST = os.path.expanduser("~/cadas_sync_staging/pentagon_items")
S = "/private/tmp/claude-501/-Users-chrissoria-Documents-CADAS/9b35f697-8be1-4913-b525-42b5d81651e1/scratchpad"
key = lambda s: (re.search(r"(\d{10,})", str(s)) or [None, None])[1]
LONG = 1280
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
if (imgs.set == "mined").any():
    raise SystemExit("pass 2 already staged")
seen = set(imgs.stem) | set(pd.read_csv(f"{C}/production_norefine/production.csv", dtype={"stem": str}).stem)

# mined
mc = pd.read_csv(f"{C}/mine/candidates.csv", dtype={"stem": str})
mined = [dict(stem=r.stem, src=r.path, country=r.country, label=r.why) for r in mc.itertuples()]
pp = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem").set_index("stem")
for s, why in (("1713102877880", "wrong_item"), ("1686062104802", "sleeve")):
    mined.append(dict(stem=s, src=pp.path[s], country=pp.country[s], label=why))

# items: other figures' pages, DR and PR
rng = np.random.default_rng(20261130)
lists = {"Rep Dom": open(f"{S}/api_Rep_Dom.txt").read().split("\n"), "Puerto_Rico": open(f"{S}/pr_api_list.txt").read().split("\n")}
items = []
for country, out, folder, n in (("DR", "DR_out", "Rep Dom", 10), ("PR", "PR_out", "Puerto_Rico", 5)):
    api = {}
    for f in lists[folder]:
        k = key(f)
        if k and (k not in api or f == f"{k}.jpg"): api[k] = f
    d = pd.read_stata(f"{D}/{out}/cog_merged.dta", columns=["c_72_2_pic", "c_72_3_pic", "c_72_4_pic", "symb_pic"], convert_categoricals=False)
    for col in d.columns:
        pool = sorted(k for k in d[col].map(key).dropna().unique() if k in api and k not in seen)
        for k in rng.permutation(pool)[:n]:
            items.append(dict(stem=k, file=api[k], folder=folder, country=country, label=col.replace("_pic", "")))
it = pd.DataFrame(items).drop_duplicates("stem")
os.makedirs(ST, exist_ok=True)
for folder, g in it.groupby("folder"):
    fl = f"{S}/items_{folder.replace(' ', '_')}.txt"; open(fl, "w").write("\n".join(g.file) + "\n")
    subprocess.run(["rclone", "copy", f"cadas-drive:{folder}/All_Image_Files", ST, "--drive-root-folder-id",
                    "1W2cJLOLxbqzOAwJhLhGSqwAfzOjg0nTo", "--files-from", fl, "--transfers", "8"], check=True)
it["src"] = ST + "/" + it.file
new = pd.concat([pd.DataFrame(mined).assign(set="mined"), it[["stem", "src", "country", "label"]].assign(set="items")], ignore_index=True)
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
print(f"pass 2: {len(add)} images, indices {base}-{base + len(add) - 1} |", add.groupby(["set", "country"]).size().to_dict(), flush=True)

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
os.makedirs(f"{C}/sheets2", exist_ok=True)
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
    W.save(f"{C}/sheets2/sheet2_{sh // 12:03d}.jpg", quality=85)
print("sheets:", (len(add) + 11) // 12)
