"""Zoomed review sheets for pass-4 mining: pages whose crop edge is crossed by 1-3 ink runs (mine/tail_candidates.csv).
Each tile = the crop area grown by 40% on every side; green = the actual crop (pad 0.15), ink crossings listed per side.
    python pentagon/crop/tail_sheets.py -> mine/tailz_NN.jpg + mine/tailz_list.csv (tile index -> stem)"""
import os, sys, ast
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.dirname(os.path.dirname(HERE)))
C = "pentagon/crop"
r = pd.read_csv(f"{C}/mine/tail_candidates.csv", dtype={"stem": str})
r = r[(r.cropped == 1) & r.edge_ink.between(1, 3)].sort_values(["country", "edge_ink", "stem"]).reset_index(drop=True)
ph = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem").set_index("stem")
f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18); tiles = []
for i, t in enumerate(r.itertuples()):
    im = ImageOps.exif_transpose(Image.open(ph.path[t.stem])).convert("RGB"); im.thumbnail((1280, 1280))
    X1, Y1, X2, Y2 = ast.literal_eval(t.crop); w, h = X2 - X1, Y2 - Y1
    ImageDraw.Draw(im).rectangle([X1, Y1, X2, Y2], outline="lime", width=3)
    z = im.crop((max(0, X1 - .4 * w), max(0, Y1 - .4 * h), min(im.size[0], X2 + .4 * w), min(im.size[1], Y2 + .4 * h)))
    z.thumbnail((396, 370)); tiles.append((z, f"{i} {t.country} {t.side}"))
for sh in range(0, len(tiles), 12):
    W = Image.new("RGB", (1600, 1200), "white")
    for k, (im, tx) in enumerate(tiles[sh:sh + 12]):
        x, y = (k % 4) * 400, (k // 4) * 400
        W.paste(im, (x, y + 24)); ImageDraw.Draw(W).text((x + 3, y + 2), tx, fill="black", font=f)
    W.save(f"{C}/mine/tailz_{sh // 12:02d}.jpg", quality=85)
r[["stem", "country", "edge_ink", "side"]].to_csv(f"{C}/mine/tailz_list.csv", index_label="tile")
print(len(tiles), "tiles,", (len(tiles) + 11) // 12, "sheets")
