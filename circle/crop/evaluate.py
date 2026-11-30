"""
CircleCrop evaluation on the held-out images (images.csv holdout == 1), never trained on.

1. Detection vs the visually verified boxes (boxes.csv):
   - recall: the crop's drawn box overlaps a verified drawn circle at IoU >= 0.5 (and >= 0.3, loose)
   - picked the printed reference instead (IoU >= 0.5 with a printed box)
   - false crop on images with no drawn circle
2. Misses vs drawing quality (Chris, 2026-11-28): a miss on a circle that barely reads as a circle may
   be the participant's failure, not the cropper's.  For every missed drawn circle, its label in
   circle/train_data.csv (closure / circularity) when it has one -- share of misses that are
   not_closed or not_circular.
3. Downstream: CircleScore v2.0 0-2 on the CROP vs Chris's label, for held-out labelled circle images.
   (The uncropped photos were all in CircleScore's training set, so the uncropped score is in-sample
   and is shown for reference only.)
4. Contact sheets of every held-out crop (green = crop, red = printed reference masked) for visual review:
   circle/crop/eval/sheet_NN.jpg; per-image results circle/crop/eval/heldout_results.csv.

    python circle/crop/evaluate.py [--thr 0.5]
"""
import os, sys, argparse
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import box_iou

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from crop_circle import load_cropper, crop_circle

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--thr", type=float, default=0.5); a = ap.parse_args()
    os.chdir(ROOT)
    C = "circle/crop"; E = f"{C}/eval"; os.makedirs(f"{E}/crops", exist_ok=True)
    imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str}).dropna(subset=["stem"])
    boxes = pd.read_csv(f"{C}/boxes.csv", dtype={"stem": str})
    lab = pd.read_csv("circle/train_data.csv")
    lab["stem"] = lab.image.str.extract(r"(\d{10,})")[0]
    lab = lab.drop_duplicates("stem").set_index("stem")
    ho = imgs[imgs.holdout == 1]
    m = load_cropper()

    from dinov2_multihead_classifier import load_trained_model, predict_single, get_device
    dev = get_device()
    cs, _ = load_trained_model("circle/checkpoints/final_model_v2.pt", dev)
    def score012(path):
        p = predict_single(cs, path, dev, use_tta=True)
        g = {d: max(v, key=v.get) for d, v in p.items()}
        return 0 if g["presence"] != "circle" else int(g["closure"] == "closed") + int(g["circularity"] == "circular")

    rows = []
    for r in ho.itertuples():
        path = f"{C}/images/{r.stem}.jpg"        # staged upright 1280 px copy
        crop, meta = crop_circle(m, path, thr=a.thr)
        t = boxes[boxes.stem == r.stem]
        tb = lambda c: torch.tensor(t[t["class"] == c][["x1", "y1", "x2", "y2"]].values, dtype=torch.float32).reshape(-1, 4)
        drawn, printed = tb("drawn_circle"), tb("printed_circle")
        iou = iou_p = 0.0
        if meta["box"] is not None:
            pb = torch.tensor([meta["box"]], dtype=torch.float32)
            if len(drawn): iou = float(box_iou(pb, drawn).max())
            if len(printed): iou_p = float(box_iou(pb, printed).max())
        row = dict(stem=r.stem, set=r.set, country=r.country, presence=r.presence, has_drawn=len(drawn) > 0,
                   cropped=crop is not None, iou=round(iou, 3), picked_printed=iou_p >= 0.5, score=meta["score"],
                   closure=lab.closure.get(r.stem), circularity=lab.circularity.get(r.stem))
        if crop is not None:
            cp = f"{E}/crops/{r.stem}.jpg"; crop.save(cp, quality=95)
            if r.set == "bench" and r.presence == "circle":
                row["machine012_crop"] = score012(cp)
        if r.set == "bench" and r.presence == "circle" and isinstance(row["closure"], str):
            row["label012"] = int(row["closure"] == "closed") + int(row["circularity"] == "circular")
        rows.append(row)
    res = pd.DataFrame(rows); res.to_csv(f"{E}/heldout_results.csv", index=False)

    pos, neg = res[res.has_drawn], res[~res.has_drawn]
    print(f"\n== held out: {len(res)} images ({len(pos)} with a drawn circle, {len(neg)} without) | thr {a.thr}")
    for name, g in [("all", res), ("labelled set", res[res.set == "bench"]), ("full-sheet", res[res.set == "fullsheet"])]:
        p, n = g[g.has_drawn], g[~g.has_drawn]
        print(f"{name:13s} recall IoU>=.5 {np.mean(p.iou >= .5):.1%} ({int((p.iou >= .5).sum())}/{len(p)}) | IoU>=.3 {np.mean(p.iou >= .3):.1%}"
              f" | printed picked {int(g.picked_printed.sum())} | false crop on no-circle {int(n.cropped.sum())}/{len(n)}")
    for c, g in res.groupby("country"):
        p = g[g.has_drawn]
        print(f"  {c}: recall {np.mean(p.iou >= .5):.1%} ({int((p.iou >= .5).sum())}/{len(p)}), false crop {int(g[~g.has_drawn].cropped.sum())}/{int((~g.has_drawn).sum())}")
    miss = pos[pos.iou < .5]
    lm = miss.dropna(subset=["closure"])
    low = lm[(lm.closure == "not_closed") | (lm.circularity == "not_circular")]
    print(f"\nmisses: {len(miss)} | with Chris's quality label: {len(lm)} | of those not_closed or not_circular: {len(low)}"
          f" ({len(low) / len(lm):.0%})" if len(lm) else f"\nmisses: {len(miss)} (none carry a quality label)")
    allpos_l = pos.dropna(subset=["closure"])
    if len(allpos_l):
        base = ((allpos_l.closure == "not_closed") | (allpos_l.circularity == "not_circular")).mean()
        print(f"  (base rate of not_closed/not_circular among all held-out labelled circles: {base:.0%})")
    d = res.dropna(subset=["label012"])
    if "machine012_crop" in d:
        dd = d.dropna(subset=["machine012_crop"])
        print(f"\nCircleScore on crops vs Chris's 0-2 label: exact {np.mean(dd.machine012_crop == dd.label012):.1%} ({int((dd.machine012_crop == dd.label012).sum())}/{len(dd)})"
              f", within one {np.mean(abs(dd.machine012_crop - dd.label012) <= 1):.1%}; not cropped: {len(d) - len(dd)}")

    # contact sheets: full image with the crop box (green) and printed boxes (red)
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
    T = 400
    for sh in range(0, len(res), 12):
        W = Image.new("RGB", (4 * T, 3 * T), "white")
        for k, r in enumerate(res.iloc[sh:sh + 12].itertuples()):
            im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB"); dr = ImageDraw.Draw(im)
            _, meta = crop_circle(m, im, thr=a.thr)
            if meta["box"]:
                dr.rectangle(meta["box"], outline="lime", width=9)
            for p in boxes[(boxes.stem == r.stem) & (boxes["class"] == "printed_circle")].itertuples():
                dr.rectangle([p.x1, p.y1, p.x2, p.y2], outline="red", width=4)
            im.thumbnail((T - 4, T - 28)); x, y = (k % 4) * T, (k // 4) * T
            W.paste(im, (x, y + 26))
            tag = "MISS" if r.has_drawn and r.iou < .5 else ("FALSE" if not r.has_drawn and r.cropped else "ok")
            ImageDraw.Draw(W).text((x + 3, y + 2), f"#{sh + k} {r.country} {r.presence if isinstance(r.presence, str) else r.set} {tag}", fill="black", font=f)
        W.save(f"{E}/sheet_{sh // 12:02d}.jpg", quality=85)
    print(f"sheets: {(len(res) + 11) // 12} in {E}/")

if __name__ == "__main__":
    main()
