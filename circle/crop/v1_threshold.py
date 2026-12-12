"""
CircleScore-crop v1 with a stricter not-circular cut (2026-12-12): no retraining, v1 checkpoints untouched.

v1 calls a circle not circular when P(not_circular) is the largest of its three circularity probabilities. Under Chris's lenient circularity rule (circle/crop/README, "Version 2 of the scorer") that over-calls
not circular. Here a circle is not circular only when P(not_circular) >= CUT. Presence and closure are unchanged.

CUT = 0.80 was checked two ways:
  - held-out (v1 test models, seeds 42/7, the 68 photos, revised labels): exact 94.9% (v1 at 0.5: 87.5%);
    not-circular caught 2-3 of 5, circular wrongly called not circular 0-2 of 41
  - no labels: on all CADAS closed circles it calls 6.5% not circular, close to the share in Chris's revised
    labels (10 of 171 closed circles, 5.8%)

    python circle/crop/v1_threshold.py     # cadas_crop/scores.csv -> cadas_crop_v1t/scores.csv + report vs Ty
"""
import os, sys, shutil
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT); os.chdir(ROOT)
C = "circle/crop"; O = f"{C}/cadas_crop_v1t"
CUT = 0.80
MODEL_NAME = f"CircleCrop + CircleScore-crop v1, not circular only if P >= {CUT:.2f} (lenient rule), 2026-12-12"


def rescore(d, cut):
    circle = d.presence_pred == "circle"
    closed = (d.closure_pred == "closed").astype(int)
    # v1's call is the argmax of three classes (circular / not_circular / na), so it can say not circular at
    # P < 0.5; cut = 0 reproduces it exactly. A cut >= 0.5 implies the argmax.
    not_circular = (d.circularity_pred != "circular") & (d.circularity_not_circular >= cut)
    not_circular |= (d.circularity_pred == "na")
    circular = (~not_circular).astype(int)
    out = (closed + circular).where(circle, 0)
    return out.where(d.machine_012.notna())          # rows v1 left unscored stay unscored


def main():
    v1 = pd.read_csv(f"{C}/cadas_crop/scores.csv", dtype={"stem": str, "pid": str})
    same = rescore(v1, 0.0)
    ok = v1.machine_012.notna()
    assert (same[ok] == v1.machine_012[ok]).all(), "rescore at cut 0 must reproduce v1"
    d = v1.copy()
    d["machine_012"] = rescore(v1, CUT)
    d["machine_circ_model"] = MODEL_NAME
    # Review flag, not a score: v1 as trained says not circular but the cut says circular (P between v1's
    # argmax and CUT). This is the band where Chris's labels were inconsistent before the lenient rule.
    d["circ_borderline"] = ((v1.machine_012 != d.machine_012) & ok).astype(int)
    os.makedirs(O, exist_ok=True)
    d.to_csv(f"{O}/scores.csv", index=False)
    u = d[ok].drop_duplicates("stem")
    cc = u[(u.presence_pred == "circle") & (u.closure_pred == "closed")]
    print(f"closed circles called not circular: v1 {np.mean(cc.circularity_pred != 'circular'):.1%} -> "
          f"{np.mean(cc.circularity_not_circular >= CUT):.1%} (n={len(cc)})")
    print("v1 (rows) vs cut (cols)\n", pd.crosstab(v1.machine_012[ok], d.machine_012[ok]))
    print(f"circ_borderline photos: {int(d[ok].drop_duplicates('stem').circ_borderline.sum())}")
    import score_cadas_crop as S
    S.O = O; S.report()


if __name__ == "__main__":
    main()
