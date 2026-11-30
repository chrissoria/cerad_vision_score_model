"""PentagonCrop: turn the visual-review decisions into boxes.csv + review_decisions.csv and fix the held-out split.

decisions_pass1.txt + decisions_pass2.txt + decisions_pass3.txt (passes 2-3: mined hard cases and other items' pages, training only), one line per image (or range 'a-b'):  'idx: DRAWN | PRINTED'
  each side is one box:  '-' none | 'P' this class's pre-pick (prelabels.csv) | 'G' / 'R' the green (drawn) / red
                         (printed) pre-pick | '2' candidate 2 | '1+3' union of parts ('P+3', 'R+G' ...) |
                         'M x1,y1,x2,y2' manual box in image fractions (from the zoom grid)
  'idx: X' drops the image (unusable: not the pentagon page, unreadable); it is listed in review_decisions.csv.
Box definitions: drawn_pentagons = tight box around ALL of the participant's copy marks (both shapes, any
attempt), excluding written text and other figures; printed_pentagons = the printed reference figure.

Held out: PentagonScore's own 48-image holdout (test_data.csv = holdout_expanded_v1.csv) + labelled training images
drawn at random (stratified by country x label) to 25% of the labelled set, + 1/3 of the PR sample.
"""
import os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(ROOT)
C = "pentagon/crop"
imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
cand = pd.read_csv(f"{C}/candidates.csv", dtype={"stem": str})
pre = pd.read_csv(f"{C}/prelabels.csv", dtype={"stem": str}).set_index("stem")
dec = {}
for line in (l for f in ("decisions_pass1.txt", "decisions_pass2.txt", "decisions_pass3.txt", "decisions_pass4.txt") if os.path.exists(f"{C}/{f}") for l in open(f"{C}/{f}")):
    line = line.split("#")[0].strip()
    if not line: continue
    k, v = line.split(":", 1)
    a, b = k.split("-") if "-" in k else (k, k)
    for i in range(int(a), int(b) + 1): dec[i] = v.strip()

def box(stem, spec, w, h, cls):
    """one box = union of its '+'-separated parts: P (this class's pre-pick), G / R (the green drawn / red printed
    pre-pick union, so a red pick that is really the drawing can be taken as drawn), N (candidate N)"""
    spec = spec.strip()
    if spec == "-": return None
    if spec.startswith("M"):
        x1, y1, x2, y2 = [float(v) for v in spec[1:].split(",")]
        return (x1 * w, y1 * h, x2 * w, y2 * h), "manual"
    parts = []
    for t in spec.split("+"):
        t = t.strip()
        if t == "P": t = "G" if cls == "drawn_pentagons" else "R"
        if t in ("G", "R"):
            q = "d" if t == "G" else "p"
            v = pre.loc[stem, [f"{q}{j}" for j in range(4)]].values.astype(float)
            assert not np.isnan(v).any(), (stem, cls, spec, "no pre-pick")
            parts.append(v)
        else:
            c = cand[(cand.stem == stem) & (cand.cand == int(t))]
            assert len(c) == 1, (stem, spec)
            parts.append(c[["x1", "y1", "x2", "y2"]].values[0].astype(float))
    a = np.array(parts)
    return (a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max()), f"review {spec}"

rows, rev = [], []
for i, r in imgs.iterrows():
    if i not in dec: continue
    rev.append(dict(idx=i, stem=r.stem, decision=dec[i]))
    if dec[i] == "X": continue
    d, p = dec[i].split("|")
    if "?" in d or "?" in p: raise SystemExit(f"undecided #{i}")
    for cls, spec in (("drawn_pentagons", d), ("printed_pentagons", p)):
        b = box(r.stem, spec, r.w, r.h, cls)
        if b: rows.append(dict(stem=r.stem, **{"class": cls}, x1=b[0][0], y1=b[0][1], x2=b[0][2], y2=b[0][3], source=b[1]))
boxes = pd.DataFrame(rows); boxes["verified_by"] = "claude visual review 2026-11-29"
boxes.to_csv(f"{C}/boxes.csv", index=False)
rv = pd.DataFrame(rev); rv["excluded"] = (rv.decision == "X").astype(int); rv.to_csv(f"{C}/review_decisions.csv", index=False)

rng = np.random.default_rng(7)
imgs["holdout"] = imgs.split.isin(["test", "holdout_expanded"]).astype(int)
bench = imgs[imgs.set == "bench"]
need = int(round(0.25 * len(bench))) - int(bench.holdout.sum())
tr = bench[bench.holdout == 0]
for _, g in tr.groupby(["country", "label"], dropna=False):
    pick = rng.permutation(g.index.values)[: int(round(len(g) * need / len(tr)))]
    imgs.loc[pick, "holdout"] = 1
pr = imgs[imgs.set == "pr"]
imgs.loc[rng.permutation(pr.index.values)[: int(round(len(pr) / 3))], "holdout"] = 1
imgs.to_csv(f"{C}/images.csv", index=False)
print(f"reviewed {len(rv)} (excluded {int(rv.excluded.sum())}) | boxes: {boxes['class'].value_counts().to_dict()} | "
      f"images with a drawing: {boxes[boxes['class']=='drawn_pentagons'].stem.nunique()} | held out: {int(imgs.holdout.sum())}")
