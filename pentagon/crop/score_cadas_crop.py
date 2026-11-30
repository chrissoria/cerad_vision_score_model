"""
Score every CADAS pentagon photo (item 32, pent_pic) with the crop pipeline and set it beside the manual scores:

    PentagonCrop (checkpoints/pentagoncrop.pt, pad 0.5 as in training, refined crop rule)  ->  PentagonScore retrained
    on crops (stepB/ckpt_final/final_model.pt, all labelled images; v3 operating rule: min rule 0.70, center_four
    calibration 2.0).  No drawing found -> 0 (fail).

Photos: DR and Cuba from the staged upright copies in pentagon/eval/cadas_scores/images (the PentagonScore v3 run);
PR from the rclone copies in ~/cadas_sync_staging/pentagon_pr_all, pentagon_pr_prod and pentagon (the Drive mount
stalls and misses uploads).  Photos named in the data but on neither are listed as missing_file.

Manual scores: cs_32 (0/1, cog_scoring, all three countries) and Ty's 0/1/2 rescoring sheet (DR and Cuba,
pentagon/eval/sheet_scored/split.csv; half == "test" is the locked half).  Flags: in_scorer_labels (a labelled image
the scorer trained on), in_cropper_set (annotated for PentagonCrop).  The fair comparison drops both.

    python pentagon/crop/score_cadas_crop.py            -> pentagon/crop/cadas_crop/scores.csv + crops/
    python pentagon/crop/score_cadas_crop.py report     -> agreement.csv
"""
import os, re, sys, subprocess
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); os.chdir(ROOT)

C = "pentagon/crop"; O = f"{C}/cadas_crop"; os.makedirs(f"{O}/crops", exist_ok=True); os.makedirs(f"{O}/in", exist_ok=True)
D = os.path.expanduser("~/Documents/CADAS/Data")
STAGED = "pentagon/eval/cadas_scores/images"
PR_DIRS = [os.path.expanduser(f"~/cadas_sync_staging/{d}") for d in ("pentagon_pr_all", "pentagon_pr_prod", "pentagon")]
PAD = 0.5
MODEL = f"{C}/stepB/ckpt_final/final_model.pt"
key = lambda s: (re.search(r"(\d{10,})", str(s)) or [None, None])[1]

def photo_list():
    rows = []
    for country, out in [("DR", "DR_out"), ("CU", "CUBA_out"), ("PR", "PR_out")]:
        if country == "PR":
            files = {}
            for d in PR_DIRS[::-1]:
                if os.path.isdir(d): files.update({key(f): f"{d}/{f}" for f in os.listdir(d) if key(f)})
        else:
            files = {key(f): f"{STAGED}/{f}" for f in os.listdir(STAGED) if key(f)}
        d = pd.read_stata(f"{D}/{out}/cog_merged.dta", columns=["pid", "pent_pic", "c_32", "cs_32"], convert_categoricals=False)
        for r in d.itertuples(index=False):
            k = key(r.pent_pic)
            rows.append(dict(country=country, pid=str(r.pid), attempt_code=r.c_32, cs_32=r.cs_32, stem=k if k in files else None,
                             photo=("ok" if k in files else "missing_file") if k else "no_photo", path=files.get(k)))
    return pd.DataFrame(rows)

def run():
    from PIL import Image
    from crop_pentagon import load_cropper, crop_pentagon
    ph = photo_list(); ph.to_csv(f"{O}/photos.csv", index=False)
    todo = ph.dropna(subset=["stem"]).drop_duplicates("stem")
    print(ph.groupby(["country", "photo"]).size().to_string(), f"\nunique photos: {len(todo)}", flush=True)
    cf = f"{O}/crop_log.csv"
    done = pd.read_csv(cf, dtype={"stem": str}) if os.path.exists(cf) else pd.DataFrame(columns=["stem"])
    m = load_cropper(); rows = []
    for i, r in enumerate(todo[~todo.stem.isin(set(done.stem))].itertuples(), 1):
        try:
            im = Image.open(r.path); im.load()
            c, meta = crop_pentagon(m, im, pad=PAD)
            if c is not None:
                c.save(f"{O}/in/{r.stem}.jpg", quality=95)
                t = c.copy(); t.thumbnail((384, 384)); t.save(f"{O}/crops/{r.stem}.jpg", quality=85)
            rows.append(dict(stem=r.stem, cropped=int(c is not None), crop_score=meta["score"], n_drawn=meta["n_drawn"], n_printed=meta["n_printed"]))
        except Exception as e:
            rows.append(dict(stem=r.stem, error=str(e)[:200])); print(f"  {r.stem}: {e}", flush=True)
        if i % 200 == 0:
            print(f"  cropped {i}", flush=True)
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); rows = []; done.to_csv(cf, index=False)
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True); done.to_csv(cf, index=False)
    import time
    while not os.path.exists(MODEL):        # cropping can start while the final scorer is still training
        time.sleep(60)
    subprocess.run([sys.executable, "dinov2_pentagon_classifier.py", "--mode", "inference", "--image_dir", f"{O}/in",
                    "--model_path", MODEL, "--output_csv", f"{O}/pred.csv", "--score_calibration", "center_four=2.0"], check=True)
    build()

def build():
    from crop_vs_whole import score_cols, labels
    ph = pd.read_csv(f"{O}/photos.csv", dtype={"stem": str, "pid": str})
    cl = pd.read_csv(f"{O}/crop_log.csv", dtype={"stem": str})
    p = pd.read_csv(f"{O}/pred.csv"); p["stem"] = p.image.map(lambda s: os.path.splitext(os.path.basename(str(s)))[0])
    p["machine_pass"], p["machine_012"] = score_cols(p)
    keep = ["stem", "machine_pass", "machine_012", "pass_probability"] + [c for c in p.columns if c.endswith("_pred") and c != "final_score_pred"]
    m = ph.drop(columns="path").merge(cl, on="stem", how="left").merge(p[keep], on="stem", how="left")
    nocrop = (m.cropped == 0)
    m.loc[nocrop, ["machine_pass", "machine_012"]] = 0
    sh = pd.read_csv("pentagon/eval/sheet_scored/split.csv", dtype={"stem": str})[["stem", "sheet_score", "half"]]
    m = m.merge(sh.rename(columns={"sheet_score": "ty_sheet_012", "half": "sheet_half"}), on="stem", how="left")
    m["in_scorer_labels"] = m.stem.isin(set(labels().stem)).astype(int)
    m["in_cropper_set"] = m.stem.isin(set(pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).stem)).astype(int)
    m["machine_pent_model"] = "PentagonCrop + PentagonScore-crop (all labels), 2026-11-29"
    m.to_csv(f"{O}/scores.csv", index=False); print("wrote", f"{O}/scores.csv", len(m), "| scored", int(m.machine_012.notna().sum()), flush=True)

def wk(a, b, k=3):
    O_ = np.zeros((k, k))
    for i, j in zip(a, b): O_[int(i), int(j)] += 1
    W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1); E = np.outer(O_.sum(1), O_.sum(0)) / O_.sum()
    return 1 - (W * O_).sum() / (W * E).sum()

def kappa01(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int); po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); return (po - pe) / (1 - pe)

def report():
    m = pd.read_csv(f"{O}/scores.csv", dtype={"stem": str, "pid": str})
    old = pd.read_csv("pentagon/eval/cadas_scores/machine_pent_scores_all.csv", dtype={"pid": str})
    old["stem"] = old.pent_pic.map(key)
    m = m.merge(old[["stem", "machine_pent_score", "machine_pent_012"]].drop_duplicates("stem"), on="stem", how="left")
    fair = m.machine_012.notna() & (m.in_scorer_labels == 0) & (m.in_cropper_set == 0)
    out = []
    print("== vs cs_32 (0/1), fair rows (never labelled or annotated)")
    for c, g in m[fair & m.cs_32.isin([0, 1])].groupby("country"):
        y, p = g.cs_32.values, g.machine_pass.values
        r = dict(ref="cs_32", country=c, n=len(g), agree=np.mean(y == p), kappa=kappa01(y, p), pass_rate=p.mean(), ref_pass=y.mean())
        o = g.dropna(subset=["machine_pent_score"])
        if len(o): r.update(v3_n=len(o), v3_agree=np.mean(o.cs_32.values == o.machine_pent_score.values),
                            new_agree_same=np.mean(o.cs_32.values == o.machine_pass.values), v3_kappa=kappa01(o.cs_32, o.machine_pent_score))
        out.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("\n== vs Ty's rescoring sheet (0/1/2, pass = 2)")
    for half in ("test", "all"):
        g0 = m[fair & m.ty_sheet_012.notna() & ((m.sheet_half == "test") if half == "test" else True)]
        for c, g in list(g0.groupby("country")) + [("all", g0)]:
            y2, s = g.ty_sheet_012.astype(int).values, g.machine_012.astype(int).values
            r = dict(ref=f"sheet_{half}", country=c, n=len(g), agree=np.mean((y2 == 2) == (g.machine_pass.values == 1)),
                     exact012=np.mean(y2 == s), within1=np.mean(abs(y2 - s) <= 1), wkappa=wk(y2, s))
            o = g.dropna(subset=["machine_pent_012"])
            if len(o): r.update(v3_n=len(o), v3_agree=np.mean((o.ty_sheet_012.values == 2) == (o.machine_pent_score.values == 1)),
                                v3_exact012=np.mean(o.ty_sheet_012.values == o.machine_pent_012.values),
                                v3_wkappa=wk(o.ty_sheet_012.astype(int), o.machine_pent_012.astype(int)))
            out.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    pd.DataFrame(out).to_csv(f"{O}/agreement.csv", index=False)
    g = m[fair & m.ty_sheet_012.notna()]
    print("\nrows = Ty sheet, cols = crop pipeline\n", pd.crosstab(g.ty_sheet_012, g.machine_012))

if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"run": run, "build": build, "report": report}[a]()
