"""
CircleScore-crop v2: retrain the scorer on Chris's labels revised under the lenient circularity rule (2026-12-12).
Why: README "Version 2 of the scorer". v1 (ckpt_circlescore_crop/, cadas_crop/) is locked and never written to.

Same recipe, split and seeds as v1 (crop_vs_whole.py / claude_labels_test.py): train on the 206 training crops
(stepB/crop, verified boxes, pad 0.5), test on the 68 held-out photos through the real pipeline (CircleCrop pad 0.5 ->
scorer; no crop -> 0), seeds 42 and 7. v1's 84.6% = mean of claude_test/ckpt_chris_s42 and _s7 on these 68.

    python circle/crop/v2_retrain.py apply            # review workbook -> corrections csv + v2/ label files
    python circle/crop/v2_retrain.py train-test 42    # (and 7) test models on the 206 revised training labels
    python circle/crop/v2_retrain.py eval             # v1 vs v2 test models on the 68, old and revised truth
    python circle/crop/v2_retrain.py train-final      # all 274 revised labels -> ckpt_circlescore_crop_v2/
    python circle/crop/v2_retrain.py check-thumbs     # v1 on the saved 384px thumbnails: 98.7% identical -> not used
    python circle/crop/v2_retrain.py crop-all         # CircleCrop (unchanged) re-run on every CADAS photo, full-size crops
                                                      # -> ~/cadas_sync_staging/circle_v2_crops (outside Documents: Drive mirror)
    python circle/crop/v2_retrain.py score-cadas      # v2 on those crops -> cadas_crop_v2/{raw,scores}.csv + report

Photo list = v1's cadas_crop/photos.csv, so v1 and v2 score the same photos.
"""
import os, sys, shutil
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); os.chdir(ROOT)
C = "circle/crop"; B = f"{C}/stepB"; T = f"{C}/claude_test"; V = f"{C}/v2"
REVIEW = f"{C}/review/circularity_review_lenient_2026-12-12.xlsx"
CORR = "circle/circularity_corrections_v2_2026-12-12.csv"
# Chris gave his decisions in chat (2026-12-12): on the not_circular tab, Excel rows 8, 9, 16, 17, 22, 29, 30, 32-36
# and 50 stay not circular, every other row flips to circular; nothing on the circular tab flips. Stored here
# because re-saving the workbook with openpyxl would drop its photos.
DECISIONS = f"{C}/review/circularity_review_decisions_2026-12-12.csv"
FINAL = f"{C}/ckpt_circlescore_crop_v2"; O2 = f"{C}/cadas_crop_v2"
MODEL_NAME = "CircleCrop + CircleScore-crop v2 (Chris's 274 labels, lenient circularity review), 2026-12-12"
s012 = lambda p, c, r: 0 if p != "circle" else int(c == "closed") + int(r == "circular")


def apply():
    os.makedirs(V, exist_ok=True)
    flips = []
    for tab, new in (("not_circular", "circular"), ("circular", "not_circular")):
        x = pd.read_excel(REVIEW, sheet_name=tab, header=2, dtype={"stem": str})
        x = x[x.stem.notna()]
        if os.path.exists(DECISIONS):      # decisions given in chat, not typed into the workbook (see DECISIONS)
            dd = pd.read_csv(DECISIONS, dtype={"stem": str}); dd = dd[dd.tab == tab]
            x = x.drop(columns=["decision", "note"]).merge(dd[["stem", "decision", "note"]], on="stem", how="left")
        bad = x[~x.decision.isin(["keep", "flip"]) & x.decision.notna()]
        assert bad.empty, f"unexpected decisions in {tab}: {bad.decision.unique()}"
        if tab == "not_circular":
            miss = x[x.decision.isna()]
            assert miss.empty, f"{len(miss)} not_circular rows still blank: every row needs keep or flip"
        f = x[x.decision == "flip"]
        flips.append(pd.DataFrame(dict(image=f.stem + ".jpg", circularity_old=tab, circularity_new=new,
                                       note=f.note, decided_by="Chris", date="2026-12-12")))
    flips = pd.concat(flips, ignore_index=True)
    flips.to_csv(CORR, index=False)
    lab = pd.read_csv(f"{B}/all_labels.csv")
    new = dict(zip(flips.image, flips.circularity_new))
    lab["circularity"] = [new.get(i, c) for i, c in zip(lab.image, lab.circularity)]
    lab.to_csv(f"{V}/all_labels.csv", index=False)
    sp = pd.read_csv(f"{B}/split.csv", dtype={"stem": str})
    sp["circularity"] = [new.get(s + ".jpg", c) for s, c in zip(sp.stem, sp.circularity)]
    sp.to_csv(f"{V}/split.csv", index=False)
    tr = sp[sp.holdout == 0].assign(image=lambda d: d.stem + ".jpg")[["image", "presence", "closure", "circularity"]]
    tr.to_csv(f"{V}/train_labels.csv", index=False)
    print(f"flips: {len(flips)} ({flips.circularity_new.value_counts().to_dict()}) -> {CORR}")
    print(f"labels {len(lab)} | train {len(tr)} | held-out flips {int(sp[sp.holdout == 1].stem.add('.jpg').isin(new).sum())}")


def train_test(seed):
    from dinov2_multihead_classifier import run_lpft_training
    run_lpft_training(image_dir=f"{B}/crop", labels_csv=f"{V}/train_labels.csv", save_dir=f"{V}/ckpt_test_s{seed}",
                      batch_size=8, seed=int(seed))


def heldout_crops():
    """CircleCrop outputs for the 68 held-out photos (made by claude_labels_test.py eval; missing = no crop)."""
    from crop_circle import load_cropper, crop_circle
    te = pd.read_csv(f"{V}/split.csv", dtype={"stem": str}); te = te[te.holdout == 1].copy()
    crops, cropper = {}, None
    for s in te.stem:
        p = f"{T}/_te_{s}.jpg"
        if os.path.exists(p): crops[s] = p; continue
        cropper = cropper or load_cropper()
        c, _ = crop_circle(cropper, f"{C}/images/{s}.jpg", pad=0.5)
        if c is not None: q = f"{V}/_te_{s}.jpg"; c.save(q); crops[s] = q
    return te, crops


def evaluate():
    from dinov2_multihead_classifier import load_trained_model, predict_single, get_device
    dev = get_device(); te, crops = heldout_crops()
    old = pd.read_csv(f"{B}/split.csv", dtype={"stem": str}).set_index("stem")
    te["truth_v2"] = [s012(*t) for t in te[["presence", "closure", "circularity"]].itertuples(index=False)]
    te["truth_v1"] = [s012(*old.loc[s, ["presence", "closure", "circularity"]]) for s in te.stem]
    models = {"v1_s42": f"{T}/ckpt_chris_s42", "v1_s7": f"{T}/ckpt_chris_s7",
              "v2_s42": f"{V}/ckpt_test_s42", "v2_s7": f"{V}/ckpt_test_s7"}
    rows = []
    for name, ck in models.items():
        m, _ = load_trained_model(f"{ck}/final_model.pt", dev); pred = []
        for s in te.stem:
            if s not in crops: pred.append(0); continue
            g = {k: max(v, key=v.get) for k, v in predict_single(m, crops[s], dev, True).items()}
            pred.append(s012(g["presence"], g["closure"], g["circularity"]))
        te[name] = pred; p = np.array(pred)
        for t in ("truth_v1", "truth_v2"):
            y = te[t].values
            rows.append(dict(model=name, truth=t, exact=np.mean(p == y), within1=np.mean(abs(p - y) <= 1), n=len(y)))
    te.to_csv(f"{V}/heldout_predictions.csv", index=False)
    r = pd.DataFrame(rows); r.to_csv(f"{V}/heldout_metrics.csv", index=False)
    print(r.round(3).to_string(index=False))
    print("\nmean of two seeds:\n", r.assign(fam=r.model.str[:2]).groupby(["fam", "truth"]).exact.mean().round(3).to_string())


def train_final():
    from dinov2_multihead_classifier import run_lpft_training
    assert not os.path.exists(f"{FINAL}/final_model.pt"), "v2 final already trained"
    run_lpft_training(image_dir=f"{B}/crop", labels_csv=f"{V}/all_labels.csv", save_dir=FINAL, batch_size=8, seed=42)


def _score_thumbs(model_path, stems, folder=None):
    from dinov2_multihead_classifier import load_trained_model, predict_single, get_device
    dev = get_device(); m, _ = load_trained_model(model_path, dev); out = []
    for i, s in enumerate(stems, 1):
        row = dict(stem=s)
        p = predict_single(m, f"{folder or C + '/cadas_crop/crops'}/{s}.jpg", dev, True)
        for dim, probs in p.items():
            for cat, prob in probs.items(): row[f"{dim}_{cat}"] = round(prob, 4)
            row[f"{dim}_pred"] = max(probs, key=probs.get)
        row["machine_012"] = s012(row["presence_pred"], row["closure_pred"], row["circularity_pred"])
        out.append(row)
        if i % 500 == 0: print(f"  {i}/{len(stems)}", flush=True)
    return pd.DataFrame(out)


def check_thumbs(n=300):
    """Re-scoring reuses CircleCrop's saved crops (384 px thumbnails; the scorer resizes to 255 then centre-crops
    224). Check that v1 on the thumbnails reproduces v1's stored scores (made from full-size crops)."""
    raw = pd.read_csv(f"{C}/cadas_crop/raw.csv", dtype={"stem": str})
    raw = raw[(raw.cropped == 1) & raw.stem.apply(lambda s: os.path.exists(f"{C}/cadas_crop/crops/{s}.jpg"))]
    smp = raw.sample(min(n, len(raw)), random_state=1)
    r = _score_thumbs(f"{C}/ckpt_circlescore_crop/final_model.pt", smp.stem.tolist())
    m = smp[["stem", "machine_012"]].merge(r[["stem", "machine_012"]], on="stem", suffixes=("_full", "_thumb"))
    print(f"v1 full-size vs thumbnail: {np.mean(m.machine_012_full == m.machine_012_thumb):.1%} identical (n={len(m)})")
    print(pd.crosstab(m.machine_012_full, m.machine_012_thumb))


CROPS = os.path.expanduser("~/cadas_sync_staging/circle_v2_crops")


def crop_all():
    """Re-run CircleCrop on every photo v1 scored; save full-size crops (what the scorer was fed in v1). Resumable."""
    from PIL import Image
    from crop_circle import load_cropper, crop_circle
    os.makedirs(CROPS, exist_ok=True); os.makedirs(O2, exist_ok=True)
    ph = pd.read_csv(f"{C}/cadas_crop/photos.csv", dtype={"stem": str})
    todo = ph.dropna(subset=["stem"]).drop_duplicates("stem")
    meta_f = f"{O2}/crop_meta.csv"
    meta = pd.read_csv(meta_f, dtype={"stem": str}) if os.path.exists(meta_f) else pd.DataFrame(columns=["stem"])
    todo = todo[~todo.stem.isin(set(meta.stem))]
    cropper = load_cropper(); buf = []
    print(f"to crop: {len(todo)}", flush=True)
    for i, r in enumerate(todo.itertuples(), 1):
        row = dict(stem=r.stem)
        try:
            im = Image.open(r.path); im.load()
            crop, m = crop_circle(cropper, im, pad=0.5)
            row.update(cropped=int(crop is not None), crop_score=m["score"], n_drawn=m["n_drawn"], n_printed=m["n_printed"])
            if crop is not None: crop.save(f"{CROPS}/{r.stem}.jpg", quality=95)
        except Exception as e:
            row.update(error=str(e)[:200]); print(f"  {r.stem}: {e}", flush=True)
        buf.append(row)
        if len(buf) >= 100 or i == len(todo):
            meta = pd.concat([meta, pd.DataFrame(buf)], ignore_index=True); buf = []
            meta.to_csv(meta_f, index=False); print(f"  cropped {len(meta)} (this run {i}/{len(todo)})", flush=True)
    raw1 = pd.read_csv(f"{C}/cadas_crop/raw.csv", dtype={"stem": str})
    j = raw1[["stem", "cropped"]].merge(meta[["stem", "cropped"]], on="stem", suffixes=("_v1", "_now")).dropna()
    print(f"crop decision same as v1: {np.mean(j.cropped_v1 == j.cropped_now):.2%} (n={len(j)})", flush=True)


def score_cadas():
    import score_cadas_crop as S
    os.makedirs(O2, exist_ok=True)
    meta = pd.read_csv(f"{O2}/crop_meta.csv", dtype={"stem": str})
    todo = meta[meta.cropped == 1]
    print(f"photos {len(meta)} | cropped {len(todo)} | no crop (score 0) {int((meta.cropped == 0).sum())}"
          f" | errors {int(meta['error'].notna().sum()) if 'error' in meta else 0}", flush=True)
    new = _score_thumbs(f"{FINAL}/final_model.pt", todo.stem.tolist(), folder=CROPS)
    raw2 = meta.merge(new, on="stem", how="left")
    nc = raw2.cropped == 0
    raw2.loc[nc, "presence_pred"] = "no_crop"; raw2.loc[nc, "machine_012"] = 0
    raw2.to_csv(f"{O2}/raw.csv", index=False)
    shutil.copy(f"{C}/cadas_crop/photos.csv", f"{O2}/photos.csv")
    S.O = O2; S.build()
    sc = pd.read_csv(f"{O2}/scores.csv", dtype={"stem": str, "pid": str})
    sc["machine_circ_model"] = MODEL_NAME; sc.to_csv(f"{O2}/scores.csv", index=False)
    S.report()
    v1 = pd.read_csv(f"{C}/cadas_crop/scores.csv", dtype={"stem": str, "pid": str})
    j = v1[["country", "item", "pid", "stem", "machine_012"]].drop_duplicates().merge(sc[["country", "item", "pid", "stem", "machine_012"]].drop_duplicates(),
                                                           on=["country", "item", "pid", "stem"], suffixes=("_v1", "_v2"))
    j = j.dropna(subset=["machine_012_v1", "machine_012_v2"])
    print(f"\nv1 vs v2 on all CADAS: {np.mean(j.machine_012_v1 == j.machine_012_v2):.1%} identical (n={len(j)})")
    print(pd.crosstab(j.machine_012_v1, j.machine_012_v2))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "apply": apply()
    elif a == "train-test": train_test(sys.argv[2])
    elif a == "eval": evaluate()
    elif a == "train-final": train_final()
    elif a == "check-thumbs": check_thumbs()
    elif a == "crop-all": crop_all()
    elif a == "score-cadas": score_cadas()
