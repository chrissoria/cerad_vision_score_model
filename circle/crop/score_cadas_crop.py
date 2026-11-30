"""
Score every CADAS circle (copy 72.1, recall 79.1) with the crop pipeline and set it beside Ty's manual
scores (cs_72_1 / cs_79_1):

    CircleCrop (checkpoints/circlecrop.pt, pad 0.5 as in training)  ->  CircleScore retrained on crops
    (ckpt_circlescore_crop/final_model.pt, all 274 labels).  No drawn circle found -> 0.

Photo per participant and item: the circle photo c_<item>_1_pic if its file exists, else the whole-sheet
photo c_<item>_4_pic where that holds the circle: Cuba (whole sheet) and the DR/PR recall (one page with all
four figures).  The DR/PR copy _4 photo is the cube page alone (checked by eye), so it is never used.  Staged copies in
circle/eval/cadas_scores/images are used when present; otherwise the file is read from the Drive mount
(not copied).  Resumable: raw results accumulate in circle/crop/cadas_crop/raw.csv.

Flags: in_scorer_labels (stem in stepB/all_labels.csv), in_cropper_set (stem annotated for CircleCrop,
images.csv).  The fair comparison drops both.

    python circle/crop/score_cadas_crop.py        -> circle/crop/cadas_crop/scores.csv + crops/
    python circle/crop/score_cadas_crop.py report
"""
import os, re, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); os.chdir(ROOT)

C = "circle/crop"; O = f"{C}/cadas_crop"; os.makedirs(f"{O}/crops", exist_ok=True)
D = os.path.expanduser("~/Documents/CADAS/Data")
DRIVE = "/Users/chrissoria/Google Drive/other computers/My Laptop (1)/documents/cadas/data/CADAS data upload"
STAGED = "circle/eval/cadas_scores/images"
API_STAGED = os.path.expanduser("~/cadas_sync_staging/circle_cu")   # Cuba photos fetched by rclone (Drive API) when the mount stalls
PAD = 0.5
key = lambda s: (re.search(r"(\d{10,})", str(s)) or [None, None])[1]

def photo_list():
    staged = {key(f): f"{STAGED}/{f}" for f in os.listdir(STAGED) if key(f) and not f.endswith(".tmp")}
    rows = []
    for country, out, folder in [("DR", "DR_out", "Rep Dom"), ("PR", "PR_out", "Puerto_Rico"), ("CU", "CUBA_out", "Cuba")]:
        files = {key(f): f"{DRIVE}/{folder}/All_Image_Files/{f}" for f in os.listdir(f"{DRIVE}/{folder}/All_Image_Files") if key(f)}
        files.update(staged)
        if country == "CU" and os.path.isdir(API_STAGED):
            files.update({key(f): f"{API_STAGED}/{f}" for f in os.listdir(API_STAGED) if key(f)})
        for item in ("72", "79"):
            cols = ["pid", f"c_{item}_1", f"cs_{item}_1", f"c_{item}_1_pic", f"c_{item}_4_pic"]
            d = pd.read_stata(f"{D}/{out}/cog_merged.dta", columns=cols, convert_categoricals=False)
            for r in d.itertuples(index=False):
                pid, att, man, p1, p4 = r
                k1, k4 = key(p1), key(p4)
                if k1 and k1 in files:   field, k = "_1", k1
                elif k4 and k4 in files and (item == "79" or country == "CU"): field, k = "_4", k4   # DR/PR copy _4 = cube page only
                else:                    field, k = ("missing_file" if (k1 or k4) else "no_photo"), None
                rows.append(dict(country=country, item=f"{item}_1", pid=str(pid), attempt_code=att, manual_012=man,
                                 photo_field=field, stem=k, path=files.get(k)))
    return pd.DataFrame(rows)

def run():
    from PIL import Image
    from dinov2_multihead_classifier import load_trained_model, predict_single, get_device
    from crop_circle import load_cropper, crop_circle
    ph = photo_list(); ph.to_csv(f"{O}/photos.csv", index=False)
    todo = ph.dropna(subset=["stem"]).drop_duplicates("stem")
    print(ph.groupby(["country", "item", "photo_field"]).size().to_string(), f"\nunique photos to score: {len(todo)}", flush=True)
    raw_f = f"{O}/raw.csv"
    raw = pd.read_csv(raw_f, dtype={"stem": str}) if os.path.exists(raw_f) else pd.DataFrame(columns=["stem"])
    seen = set(raw.stem); todo = todo[~todo.stem.isin(seen)]
    dev = get_device(); scorer, _ = load_trained_model(f"{C}/ckpt_circlescore_crop/final_model.pt", dev)
    cropper = load_cropper()
    tmp = f"{O}/_tmp.jpg"; buf = []
    for i, r in enumerate(todo.itertuples(), 1):
        row = dict(stem=r.stem)
        try:
            im = Image.open(r.path); im.load()
            crop, meta = crop_circle(cropper, im, pad=PAD)
            row.update(cropped=int(crop is not None), crop_score=meta["score"], n_drawn=meta["n_drawn"], n_printed=meta["n_printed"])
            if crop is None:
                row.update(presence_pred="no_crop", machine_012=0)
            else:
                crop.save(tmp, quality=95)
                t = crop.copy(); t.thumbnail((384, 384)); t.save(f"{O}/crops/{r.stem}.jpg", quality=85)
                p = predict_single(scorer, tmp, dev, True)
                for dim, probs in p.items():
                    for cat, prob in probs.items(): row[f"{dim}_{cat}"] = round(prob, 4)
                    row[f"{dim}_pred"] = max(probs, key=probs.get)
                row["machine_012"] = 0 if row["presence_pred"] != "circle" else \
                    int(row["closure_pred"] == "closed") + int(row["circularity_pred"] == "circular")
        except Exception as e:
            row.update(error=str(e)[:200]); print(f"  {r.stem}: {e}", flush=True)
        buf.append(row)
        if len(buf) >= 100 or i == len(todo):
            raw = pd.concat([raw, pd.DataFrame(buf)], ignore_index=True); buf = []
            raw.to_csv(raw_f, index=False); print(f"  scored {len(raw)} (this run {i}/{len(todo)})", flush=True)
    build()

def build():
    ph = pd.read_csv(f"{O}/photos.csv", dtype={"stem": str, "pid": str})
    raw = pd.read_csv(f"{O}/raw.csv", dtype={"stem": str})
    lab = {key(s) for s in pd.read_csv(f"{C}/stepB/all_labels.csv").image}
    crop_set = set(pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).stem.dropna())
    m = ph.drop(columns="path").merge(raw, on="stem", how="left")
    cube = (m.country != "CU") & (m.item == "72_1") & (m.photo_field == "_4")      # photos.csv from before the rule
    m.loc[cube, [c for c in raw.columns if c != "stem"]] = np.nan; m.loc[cube, "photo_field"] = "cube_page_only"
    m["in_scorer_labels"] = m.stem.isin(lab).astype(int); m["in_cropper_set"] = m.stem.isin(crop_set).astype(int)
    cl = f"{C}/active/my_labels.csv"     # photos Claude labelled by eye (labeled_by="Claude"); NOT used to train the final model
    m["in_claude_labels"] = m.stem.isin({key(s) for s in pd.read_csv(cl).image}).astype(int) if os.path.exists(cl) else 0
    m["machine_circ_model"] = "CircleCrop + CircleScore-crop (Chris's 274 labels), 2026-11-29"
    m.to_csv(f"{O}/scores.csv", index=False); print("wrote", f"{O}/scores.csv", len(m), flush=True)

def kappa(a, b, w=None):
    cats = [0, 1, 2]; n = len(a)
    o = np.zeros((3, 3))
    for x, y in zip(a, b): o[int(x), int(y)] += 1
    e = np.outer(o.sum(1), o.sum(0)) / n
    W = np.array([[0 if i == j else (abs(i - j) if w == "linear" else 1) for j in cats] for i in cats], float)
    return 1 - (W * o).sum() / (W * e).sum()

def report():
    m = pd.read_csv(f"{O}/scores.csv", dtype={"stem": str, "pid": str})
    old = pd.read_csv("circle/eval/cadas_scores/machine_circle_scores_all.csv", dtype={"stem": str, "pid": str})
    old = old[["country", "item", "pid", "machine_circ_012"]].drop_duplicates(["country", "item", "pid"])
    m = m.merge(old, on=["country", "item", "pid"], how="left")
    ok = m.manual_012.isin([0, 1, 2]) & m.machine_012.notna()
    fair = ok & (m.in_scorer_labels == 0) & (m.in_cropper_set == 0)
    print(f"scored photos with a manual 0-2: {ok.sum()} | fair (never labelled/annotated): {fair.sum()}\n")
    out = []
    for (c, it), g in m[fair].groupby(["country", "item"]):
        for fld, h in [("all", g), ("_1", g[g.photo_field == "_1"]), ("_4", g[g.photo_field == "_4"])]:
            if len(h) < 10: continue
            y, p = h.manual_012.values, h.machine_012.values
            r = dict(country=c, item=it, photo=fld, n=len(h), exact=np.mean(y == p), within1=np.mean(abs(y - p) <= 1),
                     kappa=kappa(y, p), kappa_lin=kappa(y, p, "linear"))
            o = h.dropna(subset=["machine_circ_012"])
            if len(o) >= 10:
                r.update(old_n=len(o), old_exact=np.mean(o.manual_012.values == o.machine_circ_012.values),
                         new_exact_same=np.mean(o.manual_012.values == o.machine_012.values),
                         old_kappa=kappa(o.manual_012.values, o.machine_circ_012.values))
            out.append(r)
    t = pd.DataFrame(out); pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False)); t.to_csv(f"{O}/agreement.csv", index=False)
    for (c, it), g in m[fair].groupby(["country", "item"]):
        print(f"\n{c} {it}: rows = Ty, cols = crop pipeline\n", pd.crosstab(g.manual_012, g.machine_012))

if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"run": run, "build": build, "report": report}[a]()
