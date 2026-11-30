"""Enlarged review views: each image at 790 px with numbered candidate boxes and a 10% coordinate grid
(labels 0-10 along the edges), 4 per sheet.  Usage: python circle/crop/zoom.py IDX [IDX ...] -> circle/crop/zoom/zoom_NN.jpg"""
import os, sys
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT)
C = "circle/crop"; os.makedirs(f"{C}/zoom", exist_ok=True)
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
cand = pd.read_csv(f"{C}/candidates.csv", dtype={"stem": str})
COL = ["red", "blue", "green", "magenta", "orange", "cyan", "purple", "brown"]
f = lambda n: ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", n)
idx = [int(a) for a in sys.argv[1:]]
T = 790
for s in range(0, len(idx), 4):
    W = Image.new("RGB", (2 * T + 10, 2 * T + 10), "white")
    for k, i in enumerate(idx[s:s + 4]):
        r = imgs.iloc[i]
        im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB"); d = ImageDraw.Draw(im)
        w, h = im.size
        for g in range(1, 10):
            d.line([(w * g / 10, 0), (w * g / 10, h)], fill=(160, 160, 255), width=1)
            d.line([(0, h * g / 10), (w, h * g / 10)], fill=(160, 160, 255), width=1)
            d.text((w * g / 10 + 2, 2), str(g), fill="blue", font=f(22)); d.text((2, h * g / 10 + 2), str(g), fill="blue", font=f(22))
        for c in cand[cand.stem == r.stem].itertuples():
            d.rectangle([c.x1, c.y1, c.x2, c.y2], outline=COL[(c.cand - 1) % 8], width=4)
            d.text((c.x1 + 5, c.y1 + 3), str(c.cand), fill=COL[(c.cand - 1) % 8], font=f(36))
        im.thumbnail((T, T - 30))
        x, y = (k % 2) * (T + 10), (k // 2) * (T + 10)
        W.paste(im, (x, y + 30)); ImageDraw.Draw(W).text((x + 4, y + 2), f"#{i} {r.country} {r.presence if isinstance(r.presence, str) else r.set}", fill="black", font=f(24))
    W.save(f"{C}/zoom/zoom_{s // 4:02d}.jpg", quality=88)
print("written", (len(idx) + 3) // 4)
