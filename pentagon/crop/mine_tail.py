"""
Mine annotation pass 4: crops that may cut off part of the copy (the borderline of production check 3: both shapes
whole, but the tail of an overshooting stroke ran past the crop edge).

The final (pass-3) cropper is run on every photo never looked at (not in images.csv, not in production checks 1-3).
For each crop (threshold 0.5, pad 0.15, the check's own crop) the ink that touches the crop's edge is measured: dark
thin strokes (pixel darker than its local mean) in a 4-pixel band just inside each side of the crop, outside any
printed-figure box and not on the photo's own edge.  `edge_ink` = the number of separate ink runs crossing the crop's
sides (`side` lists them per side, e.g. t1,b2).  Pages are ranked by it and the top ones are drawn for review by eye (ruled paper and form lines also score
high, so the list is a shortlist, not a decision).

    python pentagon/crop/mine_tail.py   -> mine/detections_pass3.csv, mine/tail_candidates.csv, mine/tail_NN.jpg
"""
import os, sys
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(os.path.dirname(HERE)))
from crop_pentagon import load_cropper, crop_pentagon, detect
C = "pentagon/crop"; OUT = f"{C}/mine/tail_candidates.csv"; DET = f"{C}/mine/detections_pass3.csv"
PAD, BAND, TOP = 0.15, 4, 72

def runs(v):
    """number of separate True runs in a 1-D boolean array"""
    v = np.r_[False, v, False].astype(int)
    return int((np.diff(v) == 1).sum())

def edge_ink(gray, box, printed, W, H):
    g = np.asarray(gray, dtype=np.float32)
    bl = np.asarray(gray.filter(ImageFilter.BoxBlur(15)), dtype=np.float32)
    ink = (bl - g) > 25
    for p in printed:                                  # ignore the printed figure (+ a margin)
        x1, y1, x2, y2 = [int(v) for v in p]; m = 10
        ink[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m] = False
    x1, y1, x2, y2 = box; w, h = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = int(max(0, x1 - PAD * w)), int(max(0, y1 - PAD * h)), int(min(W, x2 + PAD * w)), int(min(H, y2 + PAD * h))
    side = {}
    if Y1 > 2:     side["top"] = runs(ink[Y1:Y1 + BAND, X1:X2].any(0))
    if Y2 < H - 2: side["bottom"] = runs(ink[Y2 - BAND:Y2, X1:X2].any(0))
    if X1 > 2:     side["left"] = runs(ink[Y1:Y2, X1:X1 + BAND].any(1))
    if X2 < W - 2: side["right"] = runs(ink[Y1:Y2, X2 - BAND:X2].any(1))
    return (sum(side.values()), ",".join(f"{k[0]}{v}" for k, v in side.items() if v), (X1, Y1, X2, Y2))

if __name__ == "__main__":
    seen = set(pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).stem)
    for p in ("production_norefine", "production2", "production3"):
        seen |= set(pd.read_csv(f"{C}/{p}/production.csv", dtype={"stem": str}).stem)
    ph = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem")
    ph = ph[~ph.stem.isin(seen) & ph.path.map(os.path.exists)]
    print("unseen photos:", len(ph), flush=True)
    m = load_cropper(); rows, dets = [], []
    for i, r in enumerate(ph.itertuples()):
        try:
            im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"); im.thumbnail((1280, 1280))
        except Exception as e:
            print("skip", r.stem, e, flush=True); continue
        crop, meta = crop_pentagon(m, im, pad=PAD)
        b, l, s = detect(m, im)
        dets += [dict(stem=r.stem, cls="drawn" if int(ll) == 1 else "printed", score=round(float(ss), 4),
                      x1=round(float(bb[0]), 1), y1=round(float(bb[1]), 1), x2=round(float(bb[2]), 1), y2=round(float(bb[3]), 1))
                 for bb, ll, ss in zip(b, l, s) if ss >= 0.1]
        if meta["box"] is None:
            rows.append(dict(stem=r.stem, country=r.country, cropped=0, edge_ink=0, side="", crop="")); continue
        printed = [list(map(float, bb)) for bb in b[(l == 2) & (s >= 0.5)]]
        n, side, cb = edge_ink(im.convert("L"), meta["box"], printed, *im.size)
        rows.append(dict(stem=r.stem, country=r.country, cropped=1, edge_ink=n, side=side, crop=list(cb)))
        if i % 200 == 0: print(i, len(ph), flush=True)
    pd.DataFrame(dets).to_csv(DET, index=False)
    res = pd.DataFrame(rows).sort_values("edge_ink", ascending=False); res.to_csv(OUT, index=False)
    print(res.edge_ink.describe().round(2).to_string(), "\n", res[res.cropped == 1].groupby("country").edge_ink.apply(lambda x: (x > 0).mean()).round(3).to_dict(), flush=True)
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20); tiles = []
    pp = ph.set_index("stem")
    for r in res[res.cropped == 1].head(TOP).itertuples():
        im = ImageOps.exif_transpose(Image.open(pp.path[r.stem])).convert("RGB"); im.thumbnail((1280, 1280))
        ImageDraw.Draw(im).rectangle(r.crop, outline="lime", width=6)
        im.thumbnail((396, 370)); tiles.append((im, f"{len(tiles)} {r.country} {r.side} {r.stem}"))
    for sh in range(0, len(tiles), 12):
        Wd = Image.new("RGB", (1600, 1200), "white")
        for k, (im, t) in enumerate(tiles[sh:sh + 12]):
            x, y = (k % 4) * 400, (k // 4) * 400
            Wd.paste(im, (x, y + 26)); ImageDraw.Draw(Wd).text((x + 3, y + 2), t, fill="black", font=f)
        Wd.save(f"{C}/mine/tail_{sh // 12:02d}.jpg", quality=85)
    print("sheets:", (len(tiles) + 11) // 12, flush=True)
