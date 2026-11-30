"""
PentagonCrop production check 2: the unbiased fresh-photo estimate for the final cropper (pass-2 detector, refined crop
rule, threshold 0.5), drawn AFTER the rule was frozen.  The first check (production/, production_norefine/) was used to
refine the rule and to find the pass-2 photo types, so it is no longer an independent test.

Photos: 64 per country (DR, Cuba, PR) drawn with a new seed from every CADAS pentagon photo on disk
(cadas_crop/photos.csv), excluding every photo already looked at: both annotation passes (images.csv) and the first
check's 191 photos.  Contact sheets: green = the crop, red = printed reference detected (score >= 0.5).

Pass criteria (fixed before the sheets were seen), each photo checked by eye:
  right  = the crop holds the participant's whole pentagon attempt (all its marks), or no crop when there is none
  miss   = an attempt is on the page but nothing is cropped
  wrong  = anything else is cropped (the printed figure, another item's drawing, part of the copy only)

    python pentagon/crop/production_check2.py   -> pentagon/crop/production2/<country>_NN.jpg + production.csv
"""
import os, sys
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(os.path.dirname(HERE)))
from crop_pentagon import load_cropper, crop_pentagon, detect
C = "pentagon/crop"; P = f"{C}/production2"; os.makedirs(P, exist_ok=True)
N, SEED = 64, 20261201
seen = set(pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).stem) | \
       set(pd.read_csv(f"{C}/production_norefine/production.csv", dtype={"stem": str}).stem)
ph = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem")
ph = ph[~ph.stem.isin(seen) & ph.path.map(os.path.exists)]
rng = np.random.default_rng(SEED)
todo = pd.concat([g.sort_values("stem").iloc[rng.permutation(len(g))[:N]] for _, g in ph.groupby("country", sort=False)])
m = load_cropper()
f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
rows = []
for g, gd in todo.groupby("country", sort=False):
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
                         box=meta["box"], n_drawn=meta["n_drawn"], n_printed=meta["n_printed"]))
        im.thumbnail((396, 370)); tiles.append((im, f"{len(tiles)} {r.stem} {'crop %.2f' % meta['score'] if crop is not None else 'NO CROP'}"))
    for sh in range(0, len(tiles), 12):
        W = Image.new("RGB", (1600, 1200), "white")
        for k, (im, t) in enumerate(tiles[sh:sh + 12]):
            x, y = (k % 4) * 400, (k // 4) * 400
            W.paste(im, (x, y + 26)); ImageDraw.Draw(W).text((x + 3, y + 2), t, fill="black", font=f)
        W.save(f"{P}/{g}_{sh // 12:02d}.jpg", quality=85)
res = pd.DataFrame(rows); res.to_csv(f"{P}/production.csv", index=False)
print(res.groupby("group").agg(n=("stem", "size"), cropped=("cropped", "sum")))
