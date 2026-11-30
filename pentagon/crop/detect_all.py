"""
Raw detections (score >= 0.1, both classes) of the current PentagonCrop detector on every CADAS pentagon photo on disk
(cadas_crop/photos.csv), in the 1280 detection frame.  Used to mine annotation pass 3 (pages where the copy is spread
over the page: drawn detections that do not touch the chosen box) and to size how common that is.

    python pentagon/crop/detect_all.py   -> pentagon/crop/mine/detections_all.csv  (resumes by stem)
"""
import os, sys
import pandas as pd
from PIL import Image, ImageOps
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(os.path.dirname(HERE)))
from crop_pentagon import load_cropper, detect
C = "pentagon/crop"; OUT = f"{C}/mine/detections_all.csv"
ph = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem")
ph = ph[ph.path.map(os.path.exists)]
done = set(pd.read_csv(OUT, dtype={"stem": str}).stem) if os.path.exists(OUT) else set()
m = load_cropper()
first = not os.path.exists(OUT)
for i, r in enumerate(ph.itertuples()):
    if r.stem in done: continue
    try:
        im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"); im.thumbnail((1280, 1280))
    except Exception as e:
        print("skip", r.stem, e, flush=True); continue
    b, l, s = detect(m, im)
    rows = [dict(stem=r.stem, country=r.country, w=im.size[0], h=im.size[1], cls="drawn" if int(ll) == 1 else "printed",
                 score=round(float(ss), 4), x1=round(float(bb[0]), 1), y1=round(float(bb[1]), 1),
                 x2=round(float(bb[2]), 1), y2=round(float(bb[3]), 1)) for bb, ll, ss in zip(b, l, s) if ss >= 0.1]
    if not rows: rows = [dict(stem=r.stem, country=r.country, w=im.size[0], h=im.size[1], cls="none", score=0)]
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=first, index=False); first = False
    if i % 200 == 0: print(i, len(ph), flush=True)
print("done", flush=True)
