"""Turn the visual-review decisions (decisions_pass1.txt: 'idx: drawn|printed', candidate numbers,
'-' none, 'M x1,y1,x2,y2' a manual box in image fractions) into boxes.csv + review_decisions.csv,
and fix the held-out split in images.csv (25% of the labelled images, 1/3 of the full-sheet sample)."""
import os, re
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT)
C = "circle/crop"
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
cand = pd.read_csv(f"{C}/candidates.csv", dtype={"stem": str})
dec = {}
for line in open(f"{C}/decisions_pass1.txt"):
    line = line.split("#")[0].strip()
    if not line: continue
    k, v = line.split(":", 1)
    a, b = (k.split("-") + [k])[:2] if "-" in k else (k, k)
    for i in range(int(a), int(b) + 1): dec[i] = v.strip()
rows, rev = [], []
for i, r in imgs.iterrows():
    if pd.isna(r.stem) or i not in dec:
        continue
    d, p = dec[i].split("|")
    if d.strip() == "?" or p.strip() == "?":
        raise SystemExit(f"undecided #{i}")
    for cls, spec in (("drawn_circle", d), ("printed_circle", p)):
        spec = spec.strip()
        if spec == "-": continue
        if spec.startswith("M"):
            x1, y1, x2, y2 = [float(v) for v in spec[1:].split(",")]
            rows.append(dict(stem=r.stem, **{"class": cls}, x1=x1 * r.w, y1=y1 * r.h, x2=x2 * r.w, y2=y2 * r.h, source="manual"))
            continue
        for c in spec.split(","):
            b = cand[(cand.stem == r.stem) & (cand.cand == int(c))].iloc[0]
            rows.append(dict(stem=r.stem, **{"class": cls}, x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, source=f"owlv2 cand {c}"))
    rev.append(dict(idx=i, stem=r.stem, decision=dec[i]))
boxes = pd.DataFrame(rows); boxes["verified_by"] = "claude visual review 2026-11-28"
boxes.to_csv(f"{C}/boxes.csv", index=False)
pd.DataFrame(rev).to_csv(f"{C}/review_decisions.csv", index=False)
rng = np.random.default_rng(7)
imgs["holdout"] = 0
for grp, frac in (("bench", 0.25), ("fullsheet", 1 / 3)):
    for _, g in imgs[imgs.set == grp].groupby(["country", "presence"], dropna=False):
        pick = rng.permutation(g.index.values)[: int(round(len(g) * frac))]
        imgs.loc[pick, "holdout"] = 1
imgs.to_csv(f"{C}/images.csv", index=False)
n_rev = len(rev)
print(f"reviewed {n_rev} | boxes: {boxes['class'].value_counts().to_dict()} | images with a drawn circle: "
      f"{boxes[boxes['class']=='drawn_circle'].stem.nunique()} | held out: {int(imgs.holdout.sum())}")
