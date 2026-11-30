"""
PentagonCrop production check: run the cropper on fresh CADAS pentagon photos that were never annotated or trained
on, 64 per country (DR, Cuba, PR; fixed seed), and draw contact sheets (green = crop, red = printed reference
detected) for visual verification -> pentagon/crop/production/<country>_NN.jpg + production.csv.
DR/Cuba photos come from the upright copies staged by score_cadas_pentagons.py, PR photos from Drive.

    python pentagon/crop/production_check.py
"""
import os, re, sys
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from crop_pentagon import load_cropper, crop_pentagon, detect

os.chdir(ROOT)
C = "pentagon/crop"; P = f"{C}/production"; os.makedirs(P, exist_ok=True)
D = os.path.expanduser("~/Documents/CADAS/Data")
DRIVE = "/Users/chrissoria/Google Drive/other computers/My Laptop (1)/documents/cadas/data/CADAS data upload"
STAGED = "pentagon/eval/cadas_scores/images"
N = 64
key = lambda s: (re.search(r"(\d{10,})", str(s)) or [None, None])[1]
used = set(pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).stem)
rng = np.random.default_rng(1129)
groups = []
for g, out, folder in [("DR", "DR_out", "Rep Dom"), ("CU", "CUBA_out", "Cuba"), ("PR", "PR_out", "Puerto_Rico")]:
    d = pd.read_stata(f"{D}/{out}/cog_merged.dta", columns=["pid", "pent_pic"], convert_categoricals=False)
    if g == "PR":
        PRST = os.path.expanduser("~/cadas_sync_staging/pentagon_pr_prod")   # rclone copies (the mount stalls)
        files = {key(f): (f"{PRST}/{f}" if os.path.exists(f"{PRST}/{f}") else f"{DRIVE}/{folder}/All_Image_Files/{f}")
                 for f in os.listdir(f"{DRIVE}/{folder}/All_Image_Files") if key(f)}
    else:
        files = {f[:-4]: f"{STAGED}/{f}" for f in os.listdir(STAGED)}
    pool = sorted(k for k in d.pent_pic.map(key).dropna().unique() if k in files and k not in used)
    for k in rng.permutation(pool)[:N]:
        groups.append(dict(group=g, stem=k, path=files[k]))
todo = pd.DataFrame(groups)
todo = todo[(todo.group != "PR") | ~todo.path.str.startswith(DRIVE)]   # PR: photos rclone could not fetch are skipped
m = load_cropper()
f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
rows = []
for g, gd in todo.groupby("group", sort=False):
    tiles = []
    for r in gd.itertuples():
        im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"); im.thumbnail((1280, 1280))
        crop, meta = crop_pentagon(m, im)
        b, l, s = detect(m, im)
        dr = ImageDraw.Draw(im)
        for bb in b[(l == 2) & (s >= 0.5)]:
            dr.rectangle([float(v) for v in bb], outline="red", width=4)
        if meta["box"]:
            dr.rectangle(meta["box"], outline="lime", width=9)
        rows.append(dict(group=g, idx=len(tiles), stem=r.stem, cropped=crop is not None, score=meta["score"],
                         n_drawn=meta["n_drawn"], n_printed=meta["n_printed"]))
        im.thumbnail((396, 370)); tiles.append((im, f"{len(tiles)} {r.stem} {'crop %.2f' % meta['score'] if crop is not None else 'NO CROP'}"))
    for sh in range(0, len(tiles), 12):
        W = Image.new("RGB", (1600, 1200), "white")
        for k, (im, t) in enumerate(tiles[sh:sh + 12]):
            x, y = (k % 4) * 400, (k // 4) * 400
            W.paste(im, (x, y + 26)); ImageDraw.Draw(W).text((x + 3, y + 2), t, fill="black", font=f)
        W.save(f"{P}/{g}_{sh // 12:02d}.jpg", quality=85)
res = pd.DataFrame(rows); res.to_csv(f"{P}/production.csv", index=False)
print(res.groupby("group").agg(n=("stem", "size"), cropped=("cropped", "sum"), printed_seen=("n_printed", lambda s: int((s > 0).sum()))))
