"""
Extra circle labels by eye (Claude), to widen the crop scorer's training beyond Chris's 274 labels.

  select  pick crops never labelled or annotated: the least certain predictions, the predictions 2 points
          from Ty, and a random sample (by country x item); re-crop each at full resolution (CircleCrop,
          pad 0.5, as in training) -> active/img/<stem>.jpg, active/pick.csv, numbered sheets active/sheet_NN.jpg
  apply   read active/my_labels.txt  (lines "<sheet index> <code>"; code C2 closed+circular, C1 closed+not
          circular, O1 open+circular, O0 open+not circular, N no circle (a shape that is not a circle),
          D no drawing, X skip: bad crop / unreadable) -> active/my_labels.csv (image,presence,closure,circularity,labeled_by="Claude",labeled_on,why_picked).
          Every label made here is flagged labeled_by = "Claude" (user request); Chris's stay "Chris".

My standard follows Chris's actual labels. A first blind check (40 crops) suggested he was stricter; two more
blind checks showed his line is lenient (strict frame 37.5%, lenient 88%): not circular only if clearly elongated
(~1.3:1+), teardrop/pointed, or angular. The final labels use the lenient line (README, decision 11).

    python circle/crop/active_labels.py select | apply
"""
import os, re, sys
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); os.chdir(ROOT)
C = "circle/crop"; A = f"{C}/active"; os.makedirs(f"{A}/img", exist_ok=True)
N_UNCERTAIN, N_TY, N_RANDOM = 120, 60, 60

def select():
    from crop_circle import load_cropper, crop_circle
    s = pd.read_csv(f"{C}/cadas_crop/scores.csv", dtype={"stem": str, "pid": str})
    ph = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str})[["stem", "path"]].drop_duplicates("stem")
    s = s[(s.cropped == 1) & (s.in_scorer_labels == 0) & (s.in_cropper_set == 0)].drop_duplicates("stem").merge(ph, on="stem")
    s["certainty"] = np.minimum.reduce([s[[f"{k}_{v}" for v in vs]].max(axis=1) for k, vs in
                                        [("presence", ["circle", "no_circle", "no_drawing"]),
                                         ("closure", ["closed", "not_closed", "na"]),
                                         ("circularity", ["circular", "not_circular", "na"])]])
    rng = np.random.default_rng(1129); picks = []
    unc = s.sort_values("certainty").groupby(["country", "item"], group_keys=False).head(N_UNCERTAIN // 6 + 5)
    picks.append(unc.nsmallest(N_UNCERTAIN, "certainty").assign(why="uncertain"))
    rest = s[~s.stem.isin(pd.concat(picks).stem)]
    ty = rest[rest.manual_012.isin([0, 1, 2]) & ((rest.manual_012 - rest.machine_012).abs() == 2)]
    picks.append(ty.sample(min(N_TY, len(ty)), random_state=1).assign(why="ty_off_by_2"))
    rest = rest[~rest.stem.isin(pd.concat(picks).stem)]
    picks.append(rest.groupby(["country", "item"], group_keys=False).apply(lambda g: g.sample(min(len(g), N_RANDOM // 6), random_state=2)).assign(why="random"))
    p = pd.concat(picks).sample(frac=1, random_state=3).reset_index(drop=True)   # shuffle: label blind to why/prediction
    m = load_cropper()
    for r in p.itertuples():
        c, _ = crop_circle(m, r.path, pad=0.5); c.save(f"{A}/img/{r.stem}.jpg", quality=95)
    p["sheet_index"] = p.index
    p[["sheet_index", "stem", "country", "item", "why", "manual_012", "machine_012", "certainty"]].to_csv(f"{A}/pick.csv", index=False)
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
    for sh in range(0, len(p), 20):
        W = Image.new("RGB", (1500, 1250), "white")
        for i, r in enumerate(p.iloc[sh:sh + 20].itertuples()):
            im = Image.open(f"{A}/img/{r.stem}.jpg").convert("RGB"); im.thumbnail((290, 270))
            x, y = (i % 5) * 300, (i // 5) * 310
            W.paste(im, (x, y + 28)); ImageDraw.Draw(W).text((x + 2, y + 2), str(r.sheet_index), fill="red", font=f)
        W.save(f"{A}/sheet_{sh // 20:02d}.jpg", quality=85)
    print(p.groupby(["why", "country", "item"]).size().to_string(), "\nsheets:", (len(p) + 19) // 20)

CODES = {"C2": ("circle", "closed", "circular"), "C1": ("circle", "closed", "not_circular"),
         "O1": ("circle", "not_closed", "circular"), "O0": ("circle", "not_closed", "not_circular"),
         "N": ("no_circle", "na", "na"), "D": ("no_drawing", "na", "na")}

def apply():
    p = pd.read_csv(f"{A}/pick.csv", dtype={"stem": str}).set_index("sheet_index")
    rows = []
    for ln in open(f"{A}/my_labels.txt"):
        ln = ln.split("#")[0].split()
        if len(ln) != 2 or ln[1] == "X": continue
        pr, cl, ci = CODES[ln[1]]
        rows.append(dict(image=p.loc[int(ln[0]), "stem"] + ".jpg", presence=pr, closure=cl, circularity=ci,
                         labeled_by="Claude", labeled_on=str(pd.Timestamp.today().date()), why_picked=p.loc[int(ln[0]), "why"]))
    d = pd.DataFrame(rows); d.to_csv(f"{A}/my_labels.csv", index=False)
    print(len(d), d.presence.value_counts().to_dict(), d.groupby(["closure", "circularity"]).size().to_dict())

if __name__ == "__main__":
    {"select": select, "apply": apply}[sys.argv[1]]()
