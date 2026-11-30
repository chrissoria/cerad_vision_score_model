"""
Do Claude's extra labels (active/my_labels.csv, labeled_by="Claude") improve the crop scorer on Chris's held-out
labels?  Same recipe and split as crop_vs_whole.py (stepB): train on Chris's 206 training crops alone ("chris") or
plus Claude's 236 ("chris_claude"), test both on Chris's 68 held-out photos through the real pipeline (CircleCrop
pad 0.5 -> scorer; no crop -> 0).  Two seeds each.

    python circle/crop/claude_labels_test.py prepare | train <chris|chris_claude> <seed> | eval
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); os.chdir(ROOT)
C = "circle/crop"; B = f"{C}/stepB"; T = f"{C}/claude_test"; IMG = f"{T}/img"

def prepare():
    os.makedirs(IMG, exist_ok=True)
    for d in (f"{B}/crop", f"{C}/active/img"):
        for f in os.listdir(d):
            if not os.path.exists(f"{IMG}/{f}"): os.symlink(os.path.abspath(f"{d}/{f}"), f"{IMG}/{f}")
    chris = pd.read_csv(f"{B}/train_labels.csv").assign(labeled_by="Chris")
    claude = pd.read_csv(f"{C}/active/my_labels.csv")[["image", "presence", "closure", "circularity", "labeled_by"]]
    assert not set(chris.image) & set(claude.image)
    chris.to_csv(f"{T}/labels_chris.csv", index=False)
    pd.concat([chris, claude]).to_csv(f"{T}/labels_chris_claude.csv", index=False)
    print("chris", len(chris), "| chris+claude", len(chris) + len(claude))

def train(kind, seed):
    from dinov2_multihead_classifier import run_lpft_training
    run_lpft_training(image_dir=IMG, labels_csv=f"{T}/labels_{kind}.csv", save_dir=f"{T}/ckpt_{kind}_s{seed}",
                      batch_size=8, seed=int(seed))

def evaluate():
    from dinov2_multihead_classifier import load_trained_model, predict_single, get_device
    from crop_circle import load_cropper, crop_circle
    s012 = lambda p, c, r: 0 if p != "circle" else int(c == "closed") + int(r == "circular")
    dev = get_device(); cropper = load_cropper()
    te = pd.read_csv(f"{B}/split.csv", dtype={"stem": str}); te = te[te.holdout == 1].copy()
    te["truth"] = [s012(*t) for t in te[["presence", "closure", "circularity"]].itertuples(index=False)]
    crops = {}
    for r in te.itertuples():
        c, _ = crop_circle(cropper, f"{C}/images/{r.stem}.jpg", pad=0.5)
        if c is not None: p = f"{T}/_te_{r.stem}.jpg"; c.save(p); crops[r.stem] = p
    rows = []
    for ck in sorted(d for d in os.listdir(T) if d.startswith("ckpt_")):
        m, _ = load_trained_model(f"{T}/{ck}/final_model.pt", dev)
        pred = []
        for r in te.itertuples():
            if r.stem not in crops: pred.append(0); continue
            g = {k: max(v, key=v.get) for k, v in predict_single(m, crops[r.stem], dev, True).items()}
            pred.append(s012(g["presence"], g["closure"], g["circularity"]))
        te[ck] = pred; p = np.array(pred); y = te.truth.values
        rows.append(dict(model=ck, exact=np.mean(p == y), within1=np.mean(abs(p - y) <= 1), n=len(y)))
    te.to_csv(f"{T}/test_predictions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

if __name__ == "__main__":
    a = sys.argv[1]
    if a == "prepare": prepare()
    elif a == "train": train(sys.argv[2], sys.argv[3])
    elif a == "eval": evaluate()
