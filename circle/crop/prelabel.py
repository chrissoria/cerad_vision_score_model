"""
CircleCrop step 1b: pre-pick the drawn and printed circle among the OWLv2 candidates, and draw
review sheets that show only the picks (GREEN = drawn_circle, RED = printed_circle, thin grey =
other candidates with their numbers) for visual confirmation.

Rule (a starting point only; every pick is checked by eye):
  - keep candidates that are roughly round boxes (aspect 0.55-1.8) and smaller than 30% of the image
  - ink darkness of a candidate = 2nd percentile grey level inside the box; stroke weight = share of
    pixels darker than (page median - 70)
  - printed circle = the darkest, heaviest candidate if clearly darker than the page's other candidates
  - drawn circle = the best-scoring remaining candidate that does not overlap the printed one
Writes circle/crop/prelabels.csv and circle/crop/review/review_NNN.jpg.

    python circle/crop/prelabel.py
"""
import os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
C = "circle/crop"
os.makedirs(f"{C}/review", exist_ok=True)
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).dropna(subset=["stem"])
cand = pd.read_csv(f"{C}/candidates.csv", dtype={"stem": str})

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ar = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return inter / (ar(a) + ar(b) - inter + 1e-9)

rows = []
for r in imgs.itertuples():
    g = np.asarray(ImageOps.grayscale(Image.open(f"{C}/images/{r.stem}.jpg")), dtype=np.float32)
    page = float(np.median(g))
    c = cand[cand.stem == r.stem].copy()
    if len(c):
        w, h = c.x2 - c.x1, c.y2 - c.y1
        c = c[(w / h).between(0.55, 1.8) & (w * h < 0.30 * r.w * r.h) & (w > 15) & (h > 15)].copy()
    feats = []
    for k in c.itertuples():
        box = g[int(k.y1):int(k.y2), int(k.x1):int(k.x2)]
        feats.append((float(np.percentile(box, 2)), float((box < page - 70).mean())))
    c["dark"] = [f[0] for f in feats]; c["ink"] = [f[1] for f in feats]
    printed = drawn = None
    if len(c) >= 2:
        d = c.sort_values("dark")
        first, second = d.iloc[0], d.iloc[1]
        if first.dark < 60 and second.dark - first.dark > 25 and first.ink > 0.01:
            printed = first
    rest = c if printed is None else c[[iou((k.x1, k.y1, k.x2, k.y2), (printed.x1, printed.y1, printed.x2, printed.y2)) < 0.2
                                         for k in c.itertuples()]]
    if len(rest):
        drawn = rest.sort_values("score", ascending=False).iloc[0]
    rows.append(dict(stem=r.stem, drawn_cand=None if drawn is None else int(drawn.cand),
                     printed_cand=None if printed is None else int(printed.cand)))
pre = pd.DataFrame(rows)
pre.to_csv(f"{C}/prelabels.csv", index=False)
print("drawn picked:", pre.drawn_cand.notna().sum(), "| printed picked:", pre.printed_cand.notna().sum(), "of", len(pre))

try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 30)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
except Exception:
    font = small = ImageFont.load_default()
T = 400
m = imgs.merge(pre, on="stem")
for sh in range(0, len(m), 12):
    W = Image.new("RGB", (4 * T, 3 * T), "white")
    for k, r in enumerate(m.iloc[sh:sh + 12].itertuples()):
        im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
        dr = ImageDraw.Draw(im)
        for c in cand[cand.stem == r.stem].itertuples():
            col, wd = ("lime", 9) if c.cand == r.drawn_cand else (("red", 9) if c.cand == r.printed_cand else ("gray", 3))
            dr.rectangle([c.x1, c.y1, c.x2, c.y2], outline=col, width=wd)
            dr.text((c.x1 + 6, c.y1 + 2), str(c.cand), fill=col if col != "gray" else "black", font=font)
        im.thumbnail((T - 4, T - 30))
        x, y = (k % 4) * T, (k // 4) * T
        W.paste(im, (x, y + 28))
        ImageDraw.Draw(W).text((x + 4, y + 2), f"#{sh + k} {r.country} {r.presence or r.set}", fill="black", font=small)
    W.save(f"{C}/review/review_{sh // 12:03d}.jpg", quality=85)
