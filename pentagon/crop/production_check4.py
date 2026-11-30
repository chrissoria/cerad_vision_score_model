"""
PentagonCrop production check 4: the fresh-photo estimate for the pass-4 detector (refined crop rule, threshold 0.5,
pad 0.15, unchanged since check 2).  Checks 1-3 were used for development: check 3 (production3/) had one crop that
cut the tail of an overshooting stroke, which led to pass 4 (crops whose edge cuts ink, mine_tail.py).  Caveat:
passes 2-4 mined their training photos from the whole CADAS pool, so the pool sampled here holds fewer hard pages.

Photos: 64 per country (DR, Cuba, PR) drawn with a new seed from every CADAS pentagon photo on disk
(cadas_crop/photos.csv), excluding every photo already looked at: the four annotation passes (images.csv) and the
photos of checks 1-3.  Contact sheets: green = the ACTUAL crop (detection box + 15% pad, as crop_pentagon returns it),
red = printed reference detected (score >= 0.5).

Pass criteria (STRICT; fixed 2026-11-29 before the sheets were seen), each photo checked by eye, with close-ups of the
actual crop for any doubtful tile:
  right  = the crop holds the participant's whole pentagon attempt: every mark of it, including stroke tails and
           overshoots, or no crop when there is none
  miss   = an attempt is on the page but nothing is cropped
  wrong  = anything else: the printed figure or another item's drawing cropped, or ANY mark of the copy cut by the
           crop edge (part of the copy only)
A mark that runs off the photo itself is judged only as far as the photo shows it.

Acceptance (Chris, 2026-11-29, set before training finished and before any check-4 photo was drawn): the goal is met
if pass 4 is not worse than pass 3: held out >= 152/152 with 0 printed and 0 false crops (circle bar 97.7%, 0, 0),
and check 4 under these strict criteria >= 98.4% right with at most 1 wrong crop (check 3 strict: 191/192, 1 wrong).
If pass 4 is worse, the pass-3 cropper stays (checkpoints/pentagoncrop_pass3.pt).

    python pentagon/crop/production_check4.py   -> pentagon/crop/production4/<country>_NN.jpg + production.csv
"""
import os, sys
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(os.path.dirname(HERE)))
from crop_pentagon import load_cropper, crop_pentagon, detect
C = "pentagon/crop"; P = f"{C}/production4"; os.makedirs(P, exist_ok=True)
N, SEED = 64, 20261203
seen = set(pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).stem) | \
       set(pd.read_csv(f"{C}/production_norefine/production.csv", dtype={"stem": str}).stem) | \
       set(pd.read_csv(f"{C}/production2/production.csv", dtype={"stem": str}).stem) | \
       set(pd.read_csv(f"{C}/production3/production.csv", dtype={"stem": str}).stem)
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
            x1, y1, x2, y2 = meta["box"]; w, h = x2 - x1, y2 - y1; W, H = im.size
            dr.rectangle([max(0, x1 - .15 * w), max(0, y1 - .15 * h), min(W - 1, x2 + .15 * w), min(H - 1, y2 + .15 * h)],
                         outline="lime", width=5)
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
