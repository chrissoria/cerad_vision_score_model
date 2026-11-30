"""
Score every CADAS circle picture (DR and PR) with CircleScore v2.0.

Two circles per participant: the copy (item 72.1, photo c_72_1_pic) and the recall
drawing (item 79.1, photo c_79_1_pic). Cuba's cognitive form took no circle photos.

Reads the picture names from each country's cog_merged.dta, copies each original photo
from Drive byte for byte (training read the originals the same way: no rotation, no
resize), scores it with circle/checkpoints/final_model_v2.pt (test-time augmentation),
and writes one row per photo:

    circle/eval/cadas_scores/machine_circle_scores_all.csv

machine_circ_012 is the CERAD circle score on the 0/1/2 scale of the manual cs_72_1 /
cs_79_1: 0 when the model sees no circle, else +1 closed, +1 circular.
machine_circ_in_training flags photos in circle/train_data.csv (in-sample scores);
machine_circ_in_testset flags the published held-out test set.

    python score_cadas_circles.py
"""
import os, re, shutil, sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinov2_multihead_classifier import load_trained_model, predict_single, get_device

D = os.path.expanduser("~/Documents/CADAS/Data")
DRIVE = "/Users/chrissoria/Google Drive/other computers/My Laptop (1)/documents/cadas/data/CADAS data upload"
OUT = "circle/eval/cadas_scores"
MODEL = "circle/checkpoints/final_model_v2.pt"
os.makedirs(f"{OUT}/images", exist_ok=True)

def key(s):
    m = re.search(r"(\d{10,})", str(s)); return m.group(1) if m else None

trained_on = {key(p) for p in pd.read_csv("circle/train_data.csv", dtype=str).image if key(p)}
testset = {key(p) for p in pd.read_csv("circle/test_data.csv", dtype=str).iloc[:, 0] if key(p)}

frames = []
for country, out_dir, folder in [("DR", "DR_out", "Rep Dom"), ("PR", "PR_out", "Puerto_Rico")]:
    cols = ["pid", "c_72_1", "cs_72_1", "c_72_1_pic", "c_79_1", "cs_79_1", "c_79_1_pic"]
    d = pd.read_stata(f"{D}/{out_dir}/cog_merged.dta", columns=cols, convert_categoricals=False)
    files = {key(f): f for f in os.listdir(f"{DRIVE}/{folder}/All_Image_Files") if key(f)}
    for item in ("72_1", "79_1"):
        g = d[["pid", f"c_{item}", f"cs_{item}", f"c_{item}_pic"]].copy()
        g.columns = ["pid", "attempt_code", "manual_012", "pic"]
        g["item"] = item
        g["stem"] = g.pic.map(key)
        g = g.dropna(subset=["stem"])
        g["source"] = g.stem.map(lambda k: f"{DRIVE}/{folder}/All_Image_Files/{files[k]}" if k in files else "")
        g["country"] = country
        frames.append(g)
pics = pd.concat(frames, ignore_index=True)
todo = pics[pics.source != ""].drop_duplicates("stem")
print(f"circle pictures named in the data: {len(pics)} | unique files on Drive: {len(todo)}", flush=True)

def stage(row):
    dst = f"{OUT}/images/{row.stem}{os.path.splitext(row.source)[1].lower()}"
    if os.path.exists(dst):
        return None
    try:
        shutil.copyfile(row.source, dst + ".tmp"); os.replace(dst + ".tmp", dst)
    except Exception as e:
        return f"{row.stem}: {e}"

with ThreadPoolExecutor(4) as ex:   # gentle on the Drive client
    failed = []
    for i, r in enumerate(ex.map(stage, todo.itertuples()), 1):
        if r: failed.append(r)
        if i % 250 == 0: print(f"  staged {i}/{len(todo)}", flush=True)
print(f"staged {len(todo) - len(failed)}, failed {len(failed)}: {failed[:5]}", flush=True)

device = get_device()
model, _ = load_trained_model(MODEL, device)
done_csv = f"{OUT}/machine_circle_raw.csv"
done = pd.read_csv(done_csv, dtype={"stem": str}) if os.path.exists(done_csv) else pd.DataFrame()
seen = set(done.stem) if len(done) else set()
rows = []
imgs = sorted(f for f in os.listdir(f"{OUT}/images") if not f.endswith(".tmp"))
for i, f in enumerate(imgs, 1):
    stem = key(f)
    if stem in seen:
        continue
    try:
        p = predict_single(model, f"{OUT}/images/{f}", device, use_tta=True)
    except Exception as e:
        print(f"  {f}: {e}", flush=True); continue
    row = {"stem": stem}
    for dim, probs in p.items():
        for cat, prob in probs.items():
            row[f"{dim}_{cat}"] = round(prob, 4)
        row[f"{dim}_pred"] = max(probs, key=probs.get)
    rows.append(row)
    if len(rows) % 200 == 0:
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); rows = []
        done.to_csv(done_csv, index=False); print(f"  scored {len(done)}/{len(imgs)}", flush=True)
done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
done.to_csv(done_csv, index=False)

def score(r):
    if pd.isna(r.presence_pred): return float("nan")
    if r.presence_pred != "circle": return 0
    return int(r.closure_pred == "closed") + int(r.circularity_pred == "circular")
done["machine_circ_012"] = done.apply(score, axis=1)
m = pics.merge(done, on="stem", how="left")
m["machine_circ_in_training"] = m.stem.isin(trained_on).astype(int)
m["machine_circ_in_testset"] = m.stem.isin(testset).astype(int)
m["machine_circ_model"] = "CircleScore v2.0"
m.drop(columns=["source"]).to_csv(f"{OUT}/machine_circle_scores_all.csv", index=False)
print("rows", len(m), "| scored", int(m.machine_circ_012.notna().sum()), "| in training", int(m.machine_circ_in_training.sum()), flush=True)
print("done", flush=True)
