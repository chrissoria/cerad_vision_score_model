"""QA sheets of the final verified boxes (green = drawn_pentagons, red = printed_pentagons), 16 per sheet.
    python pentagon/crop/qa_sheets.py IDX [IDX ...]  -> pentagon/crop/qa/qa_NN.jpg"""
import os, sys
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT)
C = "pentagon/crop"; os.makedirs(f"{C}/qa", exist_ok=True)
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str}); boxes = pd.read_csv(f"{C}/boxes.csv", dtype={"stem": str})
f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
idx = [int(a) for a in sys.argv[1:]]; T = 400
for s in range(0, len(idx), 16):
    W = Image.new("RGB", (4 * T, 4 * T), "white")
    for k, i in enumerate(idx[s:s + 16]):
        r = imgs.iloc[i]; im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB"); d = ImageDraw.Draw(im)
        for b in boxes[boxes.stem == r.stem].itertuples():
            d.rectangle([b.x1, b.y1, b.x2, b.y2], outline="lime" if b[2] == "drawn_pentagons" else "red", width=8)
        im.thumbnail((T - 4, T - 26)); x, y = (k % 4) * T, (k // 4) * T
        W.paste(im, (x, y + 24)); ImageDraw.Draw(W).text((x + 3, y + 2), f"#{i} {r.country}", fill="black", font=f)
    W.save(f"{C}/qa/qa_{s // 16:02d}.jpg", quality=85)
print("sheets", (len(idx) + 15) // 16)
