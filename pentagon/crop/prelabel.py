"""
PentagonCrop step 1b: pre-pick the drawing and the printed reference among the OWLv2 candidates, and draw review
sheets that show the picks (GREEN = drawn_pentagons, RED = printed_pentagons, thin grey = other candidates with their
numbers) for visual confirmation.  Same role as circle/crop/prelabel.py.

Rule (a starting point only; every pick is checked by eye):
  - keep candidates smaller than 55% of the image and at least 4% of its width
  - "figure" candidates = aspect 0.6-3.5 and at least 1.5% of the image
  - the best-scoring pair of figure candidates that do not overlap (IoU < 0.1), one above the other:
    upper = printed, lower = drawn (DR/PR forms print the reference above the drawing space)
  - else drawn = the best-scoring figure candidate, no printed (Cuba's early forms have no printed reference)
  - each pick then grows to the union of the candidates in its horizontal band (each pentagon is often its own box);
    the union never takes a box that overlaps the other pick
Writes pentagon/crop/prelabels.csv and pentagon/crop/review/review_NNN.jpg.

    python pentagon/crop/prelabel.py
"""
import os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
C = "pentagon/crop"
os.makedirs(f"{C}/review", exist_ok=True)
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
cand = pd.read_csv(f"{C}/candidates.csv", dtype={"stem": str})

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ar = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return inter / (ar(a) + ar(b) - inter + 1e-9)

rows = []
for r in imgs.itertuples():
    c = cand[cand.stem == r.stem].copy()
    w, h = c.x2 - c.x1, c.y2 - c.y1
    c = c[(w * h < 0.55 * r.w * r.h) & (w > 0.04 * r.w) & (h > 0.04 * r.w)]
    fig = c[((c.x2 - c.x1) / (c.y2 - c.y1)).between(0.6, 3.5) & ((c.x2 - c.x1) * (c.y2 - c.y1) > 0.015 * r.w * r.h)]
    fig = fig.sort_values("score", ascending=False)
    drawn = printed = None
    best = -1
    for i in range(len(fig)):           # best-scoring pair of separate figures, one above the other
        for j in range(i + 1, len(fig)):
            a, b = fig.iloc[i], fig.iloc[j]
            if iou((a.x1, a.y1, a.x2, a.y2), (b.x1, b.y1, b.x2, b.y2)) < 0.1 and \
               (a.y2 <= b.y1 + 0.08 * r.h or b.y2 <= a.y1 + 0.08 * r.h) and a.score + b.score > best:
                best = a.score + b.score
                printed, drawn = (a, b) if a.y1 < b.y1 else (b, a)
    if drawn is None and len(fig):
        drawn = fig.iloc[0]
    if drawn is None and len(c):
        drawn = c.sort_values("score", ascending=False).iloc[0]

    def grow(seed, avoid):
        """union of the seed with the candidates in its horizontal band: each pentagon is often its own box"""
        if seed is None: return None, []
        bx = [seed.x1, seed.y1, seed.x2, seed.y2]; used = [int(seed.cand)]
        for k in c.sort_values("score", ascending=False).itertuples():
            if int(k.cand) in used or (k.x2 - k.x1) * (k.y2 - k.y1) > 0.25 * r.w * r.h: continue
            yov = max(0, min(k.y2, bx[3]) - max(k.y1, bx[1])) / (k.y2 - k.y1)
            xgap = max(0, max(k.x1, bx[0]) - min(k.x2, bx[2]))
            if yov < 0.6 or xgap > 0.15 * r.w: continue
            if avoid is not None and iou((k.x1, k.y1, k.x2, k.y2), avoid) > 0.05: continue
            nb = [min(bx[0], k.x1), min(bx[1], k.y1), max(bx[2], k.x2), max(bx[3], k.y2)]
            if (nb[3] - nb[1]) > 1.35 * (bx[3] - bx[1]): continue        # must stay in the band
            bx = nb; used.append(int(k.cand))
        return bx, used
    pb, pu = grow(printed, None if drawn is None else (drawn.x1, drawn.y1, drawn.x2, drawn.y2))
    db, du = grow(drawn, None if pb is None else tuple(pb))
    rows.append(dict(stem=r.stem, drawn_cand="+".join(map(str, du)) or None, printed_cand="+".join(map(str, pu)) or None,
                     **{f"d{j}": (db[j] if db else None) for j in range(4)}, **{f"p{j}": (pb[j] if pb else None) for j in range(4)}))
pre = pd.DataFrame(rows)
pre.to_csv(f"{C}/prelabels.csv", index=False)
print("drawn picked:", pre.drawn_cand.notna().sum(), "| printed picked:", pre.printed_cand.notna().sum(), "of", len(pre))

font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 30)
small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
T = 400
m = imgs.merge(pre, on="stem")
for sh in range(0, len(m), 12):
    W = Image.new("RGB", (4 * T, 3 * T), "white")
    for k, r in enumerate(m.iloc[sh:sh + 12].itertuples()):
        im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB")
        dr = ImageDraw.Draw(im)
        for c in cand[cand.stem == r.stem].itertuples():
            dr.rectangle([c.x1, c.y1, c.x2, c.y2], outline="gray", width=3)
            dr.text((c.x1 + 6, c.y1 + 2), str(c.cand), fill="black", font=font)
        if pd.notna(r.p0): dr.rectangle([r.p0, r.p1, r.p2, r.p3], outline="red", width=9)
        if pd.notna(r.d0): dr.rectangle([r.d0, r.d1, r.d2, r.d3], outline="lime", width=9)
        im.thumbnail((T - 4, T - 30))
        x, y = (k % 4) * T, (k // 4) * T
        W.paste(im, (x, y + 28))
        ImageDraw.Draw(W).text((x + 4, y + 2), f"#{sh + k} {r.country} {r.label if isinstance(r.label, str) else r.set}", fill="black", font=small)
    W.save(f"{C}/review/review_{sh // 12:03d}.jpg", quality=85)
print("review sheets:", (len(m) + 11) // 12)
