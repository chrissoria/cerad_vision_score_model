"""Hard-case mining (after the first fresh-photo check): contact sheets of CADAS photos the full run flags as unusual
(DR/PR with no printed figure found, Cuba with a printed figure found, DR/PR the cropper declined), with every
detection >= 0.3 drawn (green drawn, red printed, score shown), for review by eye -> pentagon/crop/mine/mine_NN.jpg"""
import os, sys
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(os.path.dirname(os.path.dirname(HERE)))
from crop_pentagon import load_cropper, detect
C = "pentagon/crop"; os.makedirs(f"{C}/mine", exist_ok=True)
m = pd.read_csv(f"{C}/cadas_crop/scores.csv", dtype={"stem": str}).dropna(subset=["cropped"]).drop_duplicates("stem")
ph = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str}).dropna(subset=["stem"]).drop_duplicates("stem").set_index("stem").path
ann = set(pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).stem); prod = set(pd.read_csv(f"{C}/production/production.csv", dtype={"stem": str}).stem)
m = m[~m.stem.isin(ann | prod)]
cand = pd.concat([m[(m.country != "CU") & (m.n_printed == 0)].assign(why="no_printed"),
                  m[(m.country == "CU") & (m.n_printed > 0)].assign(why="cu_printed"),
                  m[(m.country != "CU") & (m.cropped == 0) & (m.n_printed > 0)].assign(why="declined")]).reset_index(drop=True)
cand["path"] = cand.stem.map(ph); cand.to_csv(f"{C}/mine/candidates.csv")
mod = load_cropper(); f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
for sh in range(0, len(cand), 12):
    W = Image.new("RGB", (1600, 1200), "white")
    for k, r in enumerate(cand.iloc[sh:sh + 12].itertuples()):
        im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"); im.thumbnail((1280, 1280))
        b, l, s = detect(mod, im); d = ImageDraw.Draw(im)
        for bb, ll, ss in zip(b, l, s):
            if ss < 0.3: continue
            bb = [float(v) for v in bb]; col = "lime" if ll == 1 else "red"
            d.rectangle(bb, outline=col, width=6); d.text((bb[0] + 6, bb[1] + 4), f"{float(ss):.2f}", fill=col, font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 34))
        im.thumbnail((396, 370)); x, y = (k % 4) * 400, (k // 4) * 400
        W.paste(im, (x, y + 26)); ImageDraw.Draw(W).text((x + 4, y + 2), f"#{sh + k} {r.country} {r.why}", fill="black", font=f)
    W.save(f"{C}/mine/mine_{sh // 12:02d}.jpg", quality=85)
print(len(cand), cand.why.value_counts().to_dict())
