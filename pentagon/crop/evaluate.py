"""
PentagonCrop evaluation on the held-out images (images.csv holdout == 1), never trained on.

Detection vs the visually verified boxes (boxes.csv):
  - recall: the crop's drawn box overlaps the verified drawn box at IoU >= 0.5 (and >= 0.3, loose)
  - picked the printed reference instead (IoU >= 0.5 with a printed box)
  - false crop on images with no drawing
Misses vs drawing quality: for every miss, its PentagonScore label (final 0/1 pass from the six heads) when it has one.
Contact sheets of every held-out image (green = crop box, red = verified printed box): pentagon/crop/eval/sheet_NN.jpg;
per-image results pentagon/crop/eval/heldout_results.csv; crops in pentagon/crop/eval/crops/.

    python pentagon/crop/evaluate.py [--thr 0.5] [--no_refine] [--spread]
"""
import os, sys, argparse
import numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import box_iou

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from crop_pentagon import load_cropper, crop_pentagon

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--no_refine", action="store_true"); ap.add_argument("--spread", action="store_true"); a = ap.parse_args()
    os.chdir(ROOT)
    C = "pentagon/crop"; E = f"{C}/eval"; os.makedirs(f"{E}/crops", exist_ok=True)
    imgs = pd.read_csv(f"{C}/images.csv", dtype={"stem": str})
    rv = pd.read_csv(f"{C}/review_decisions.csv", dtype={"stem": str})
    imgs = imgs[imgs.stem.isin(rv[rv.excluded == 0].stem)]
    boxes = pd.read_csv(f"{C}/boxes.csv", dtype={"stem": str})
    ho = imgs[imgs.holdout == 1]
    m = load_cropper()
    rows = []
    for r in ho.itertuples():
        crop, meta = crop_pentagon(m, f"{C}/images/{r.stem}.jpg", thr=a.thr, refine=not a.no_refine, spread=a.spread)
        t = boxes[boxes.stem == r.stem]
        tb = lambda c: torch.tensor(t[t["class"] == c][["x1", "y1", "x2", "y2"]].values, dtype=torch.float32).reshape(-1, 4)
        drawn, printed = tb("drawn_pentagons"), tb("printed_pentagons")
        iou = iou_p = 0.0
        if meta["box"] is not None:
            pb = torch.tensor([meta["box"]], dtype=torch.float32)
            if len(drawn): iou = float(box_iou(pb, drawn).max())
            if len(printed): iou_p = float(box_iou(pb, printed).max())
        rows.append(dict(stem=r.stem, set=r.set, country=r.country, label=r.label, has_drawn=len(drawn) > 0,
                         cropped=crop is not None, iou=round(iou, 3), picked_printed=iou_p >= 0.5, score=meta["score"], box=meta["box"]))
        if crop is not None:
            crop.save(f"{E}/crops/{r.stem}.jpg", quality=95)
    res = pd.DataFrame(rows); res.to_csv(f"{E}/heldout_results.csv", index=False)

    pos, neg = res[res.has_drawn], res[~res.has_drawn]
    print(f"\n== held out: {len(res)} images ({len(pos)} with a drawing, {len(neg)} without) | thr {a.thr}")
    for name, g in [("all", res), ("labelled set", res[res.set == "bench"]), ("PR sample", res[res.set == "pr"])]:
        p, n = g[g.has_drawn], g[~g.has_drawn]
        print(f"{name:13s} recall IoU>=.5 {np.mean(p.iou >= .5):.1%} ({int((p.iou >= .5).sum())}/{len(p)}) | IoU>=.3 {np.mean(p.iou >= .3):.1%}"
              f" | mean IoU {p.iou.mean():.2f} | printed picked {int(g.picked_printed.sum())} | false crop on no-drawing {int(n.cropped.sum())}/{len(n)}")
    for c, g in res.groupby("country"):
        p = g[g.has_drawn]
        print(f"  {c}: recall {np.mean(p.iou >= .5):.1%} ({int((p.iou >= .5).sum())}/{len(p)}), false crop {int(g[~g.has_drawn].cropped.sum())}/{int((~g.has_drawn).sum())}")
    miss = pos[pos.iou < .5]
    print(f"misses: {len(miss)} -> {miss[['stem', 'country', 'iou', 'cropped']].to_dict('records')}")

    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
    T = 400
    for sh in range(0, len(res), 12):
        W = Image.new("RGB", (4 * T, 3 * T), "white")
        for k, r in enumerate(res.iloc[sh:sh + 12].itertuples()):
            im = Image.open(f"{C}/images/{r.stem}.jpg").convert("RGB"); dr = ImageDraw.Draw(im)
            if isinstance(r.box, list):
                dr.rectangle(r.box, outline="lime", width=9)
            for p in boxes[(boxes.stem == r.stem) & (boxes["class"] == "printed_pentagons")].itertuples():
                dr.rectangle([p.x1, p.y1, p.x2, p.y2], outline="red", width=4)
            im.thumbnail((T - 4, T - 28)); x, y = (k % 4) * T, (k // 4) * T
            W.paste(im, (x, y + 26))
            tag = "MISS" if r.has_drawn and r.iou < .5 else ("FALSE" if not r.has_drawn and r.cropped else "ok")
            ImageDraw.Draw(W).text((x + 3, y + 2), f"#{sh + k} {r.country} {r.label if isinstance(r.label, str) else r.set} {tag}", fill="black", font=f)
        W.save(f"{E}/sheet_{sh // 12:02d}.jpg", quality=85)
    print(f"sheets: {(len(res) + 11) // 12} in {E}/")

if __name__ == "__main__":
    main()
