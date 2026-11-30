"""
Mine annotation pass 3: pages where the participant's copy is spread over the page (the failure type of production
check 2: a copy drawn as several shapes in different places, so the chosen box held only part of it).

From mine/detections_all.csv (detect_all.py) the crop rule is re-applied to every photo (threshold 0.5, refined rule):
  spread_change  the spread rule (every confident drawn box) gives a different box than the touch rule
  weak_apart     a weaker drawn detection (0.15 <= score < 0.5) that does not touch the chosen box and is not on a
                 printed figure: a possible missed part of the copy (or a false detection)
Photos already looked at (images.csv, production checks 1 and 2) are left out.

    python pentagon/crop/mine_spread.py   -> mine/spread_candidates.csv + mine/spread_NN.jpg (green = chosen box,
                                             yellow = other confident drawn, orange = weak drawn, red = printed)
"""
import os, sys
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.dirname(os.path.dirname(HERE)))
C = "pentagon/crop"

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0

def touch(a, b): return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]

def rule(g, thr=0.5, spread=False):
    """crop_pentagon's rule on saved detections -> (box, printed, drawn kept, weak drawn)"""
    D = [(r.score, (r.x1, r.y1, r.x2, r.y2)) for r in g.itertuples() if r.cls == "drawn"]
    P = [(r.score, (r.x1, r.y1, r.x2, r.y2)) for r in g.itertuples() if r.cls == "printed" and r.score >= thr]
    dc = [d for d in D if d[0] >= thr]
    P = [p for p in P if not any(iou(p[1], d[1]) >= 0.5 and d[0] > p[0] for d in dc)]
    ok = lambda d: not P or max(iou(d[1], p[1]) for p in P) < 0.3
    dc = [d for d in dc if ok(d)]
    if not dc: return None, P, [], [d for d in D if 0.15 <= d[0] < thr and ok(d)]
    x = list(max(dc)[1]); grew = True
    while grew:
        grew = False
        for _, o in dc:
            if (spread or touch(o, x)) and (o[0] < x[0] - 1 or o[1] < x[1] - 1 or o[2] > x[2] + 1 or o[3] > x[3] + 1):
                x = [min(x[0], o[0]), min(x[1], o[1]), max(x[2], o[2]), max(x[3], o[3])]; grew = True
    weak = [d for d in D if 0.15 <= d[0] < thr and ok(d) and not touch(d[1], x)]
    return x, P, dc, weak

if __name__ == "__main__":
    det = pd.read_csv(f"{C}/mine/detections_all.csv", dtype={"stem": str})
    seen = set(pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).stem) | \
           set(pd.read_csv(f"{C}/production_norefine/production.csv", dtype={"stem": str}).stem) | \
           set(pd.read_csv(f"{C}/production2/production.csv", dtype={"stem": str}).stem)
    ph = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem").set_index("stem")
    rows = []
    for s, g in det.groupby("stem", sort=False):
        t, P, dc, weak = rule(g); sp = rule(g, spread=True)[0]
        why = "spread_change" if t is not None and sp != t else ("weak_apart" if weak else "")
        rows.append(dict(stem=s, country=g.country.iloc[0], seen=s in seen, why=why, n_conf=len(dc),
                         max_weak=max([w[0] for w in weak], default=0)))
    res = pd.DataFrame(rows)
    print("all photos:", len(res)); print(pd.crosstab(res.why, res.country, margins=True))
    cand = res[(res.why != "") & ~res.seen].sort_values(["why", "country", "max_weak"], ascending=[True, True, False])
    print("unseen candidates:", len(cand), cand.groupby(["why", "country"]).size().to_dict())
    cand.to_csv(f"{C}/mine/spread_candidates.csv", index=False)
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
    tiles = []
    for r in cand.itertuples():
        g = det[det.stem == r.stem]; t, P, dc, weak = rule(g)
        im = ImageOps.exif_transpose(Image.open(ph.path[r.stem])).convert("RGB"); im.thumbnail((1280, 1280)); dr = ImageDraw.Draw(im)
        for _, p in P: dr.rectangle(p, outline="red", width=4)
        for _, d in weak: dr.rectangle(d, outline="orange", width=5)
        for _, d in dc: dr.rectangle(d, outline="yellow", width=5)
        if t: dr.rectangle(t, outline="lime", width=8)
        im.thumbnail((396, 370)); tiles.append((im, f"{len(tiles)} {r.country} {r.why[:6]} {r.stem}"))
    for sh in range(0, len(tiles), 12):
        W = Image.new("RGB", (1600, 1200), "white")
        for k, (im, tx) in enumerate(tiles[sh:sh + 12]):
            x, y = (k % 4) * 400, (k // 4) * 400
            W.paste(im, (x, y + 26)); ImageDraw.Draw(W).text((x + 3, y + 2), tx, fill="black", font=f)
        W.save(f"{C}/mine/spread_{sh // 12:02d}.jpg", quality=85)
    print("sheets:", (len(tiles) + 11) // 12)
