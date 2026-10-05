"""
Score every CADAS pentagon picture (DR and Cuba) with the released PentagonScore weights.

Reads the picture names from each country's cog_merged.dta, stages an upright 1024 px
copy of each photo from Drive (as the training images were staged), scores them with
cat-cog's pentagon_score(), and writes one row per pid:

    pentagon/eval/cadas_scores/machine_pent_score_{DR,CU}.csv

Those two files are the input to the "MERGE MACHINE PENTAGON SCORE" block in the CADAS
pipeline (Do/Read/Cog_Scoring_Read.do). After re-running this script, copy them to
CADAS/Data/DR_in/, CADAS/Data/CUBA_in/ and CADAS/Data/consensus/.

`machine_pent_score` is the form's single point (both criteria); `machine_pent_012` gives
one point per criterion on the 0/1/2 scale of the manual re-scoring sheet.
`machine_pent_in_training` flags drawings in pentagon/train_data.csv, whose machine
score is in-sample. Paths are specific to this machine.

    python score_cadas_pentagons.py
"""
import json, os, re, shutil, sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, "/Users/chrissoria/Documents/Research/cat-cog/src")
from catcog import pentagon_score

D = os.path.expanduser("~/Documents/CADAS/Data")
DRIVE = "/Users/chrissoria/Google Drive/other computers/My Laptop (1)/documents/cadas/data/CADAS data upload"
OUT = "pentagon/eval/cadas_scores"
RELEASE = "pentagon/checkpoints/hf_release"

def key(s):
    m = re.search(r"(\d{10,})", str(s)); return m.group(1) if m else None

train = pd.read_csv("pentagon/train_data.csv", dtype=str)
trained_on = {key(f) for f, p in zip(train.filename, train.image) if key(f)}
holdout = {key(f) for f in pd.read_csv("pentagon/test_data.csv", dtype=str).filename if key(f)}

frames = []
for country, out_dir, folder in [("DR", "DR_out", "Rep Dom"), ("CU", "CUBA_out", "Cuba")]:
    d = pd.read_stata(f"{D}/{out_dir}/cog_merged.dta", columns=["pid", "pent_pic", "c_32"], convert_categoricals=False)
    d["stem"] = d.pent_pic.map(key)
    d = d.dropna(subset=["stem"]).drop_duplicates("stem")
    files = {key(f): f for f in os.listdir(f"{DRIVE}/{folder}/All_Image_Files") if key(f)}
    d["source"] = d.stem.map(lambda k: f"{DRIVE}/{folder}/All_Image_Files/{files[k]}" if k in files else "")
    d["country"] = country
    frames.append(d)
pics = pd.concat(frames, ignore_index=True)
todo = pics[pics.source != ""]
print(f"pictures named in the data: {len(pics)} | file on Drive: {len(todo)}", flush=True)

def stage(row):
    dst = f"{OUT}/images/{row.stem}.jpg"
    if os.path.exists(dst):
        return None
    # Same staging as training: upright, long side 1024, quality 95. Reuse copies already made.
    for staged in (f"pentagon/eval/sheet_scored/images/{row.stem}.jpg", f"pentagon/augmented_images/{row.stem}__rot0.jpg"):
        if os.path.exists(staged):
            shutil.copy(staged, dst); return None
    try:
        img = ImageOps.exif_transpose(Image.open(row.source)).convert("RGB")
        img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        img.save(dst + ".tmp", "JPEG", quality=95); os.replace(dst + ".tmp", dst)
    except Exception as e:
        return f"{row.stem}: {e}"

with ThreadPoolExecutor(8) as ex:
    failed = []
    for i, r in enumerate(ex.map(stage, todo.itertuples()), 1):
        if r: failed.append(r)
        if i % 200 == 0: print(f"  staged {i}/{len(todo)}", flush=True)
print(f"staged {len(todo) - len(failed)}, failed {len(failed)}: {failed[:5]}", flush=True)

res = pentagon_score(f"{OUT}/images", local_dir=RELEASE, progress=False)
res["stem"] = res.image_file.map(key)
# 0-2 score on the re-scoring sheet's scale: one point when both shapes are five-sided
# (overlap not required), one when the crossing is four-sided (which requires the overlap).
res["score_012"] = res["5_sides_left_point"] * res["5_sides_right_point"] + res["center_four_point"]
m = pics.merge(res, on="stem", how="left")
out = pd.DataFrame({
    "country": m.country, "pid": m.pid, "pent_pic": m.pent_pic, "c_32": m.c_32,
    "machine_pent_score": m.score, "machine_pent_012": m.score_012, "machine_pent_criterion_a": m.criterion_a, "machine_pent_criterion_b": m.criterion_b,
    "machine_pent_pass_prob": m.pass_probability,
    "machine_pent_in_training": m.stem.isin(trained_on).astype(int),
    "machine_pent_model": "PentagonScore v" + json.load(open(f"{RELEASE}/config.json"))["version"],
})
out.to_csv(f"{OUT}/machine_pent_scores_all.csv", index=False)
res.to_csv(f"{OUT}/machine_pent_full_output.csv", index=False)
for country, g in out.groupby("country"):
    # One row per pid for the Stata merge. A pid with two cognitive records keeps the
    # attempted one (c_32 == 1), else the first.
    g = g.assign(_attempted=(g.c_32 == 1).astype(int)).sort_values("_attempted", ascending=False, kind="stable")
    g = g.drop_duplicates("pid").drop(columns="_attempted").sort_values("pid")
    g.drop(columns="country").to_csv(f"{OUT}/machine_pent_score_{country}.csv", index=False)
    print(country, "rows", len(g), "| scored", int(g.machine_pent_score.notna().sum()), "| pass rate %.1f%%" % (100 * g.machine_pent_score.dropna().astype(int).mean()),
          "| in training", int(g.machine_pent_in_training.sum()), "| no picture file", int(g.machine_pent_score.isna().sum()), flush=True)
print("done", flush=True)
