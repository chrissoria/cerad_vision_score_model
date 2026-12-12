"""
Export the locked crop-then-score results to the CADAS Stata pipeline's input folders (one row per pid).

    pentagon/crop/cadas_crop/scores.csv  (PentagonCrop + PentagonScore-crop, locked 2026-11-30)
        -> CADAS/Data/{DR,CUBA,PR}_in/machine_pent_score_{DR,CU,PR}.csv
    circle/crop/cadas_crop_v2/scores.csv (CircleCrop + CircleScore-crop v2, lenient circularity labels, 2026-12-12;
                                          v1 = circle/crop/cadas_crop/scores.csv, locked 2026-11-30)
        -> CADAS/Data/{DR,CUBA,PR}_in/machine_circ_score_{DR,CU,PR}.csv

Read/Cog_Scoring_Read.do merges them by pid (machine_pent_012 / machine_pent_score, machine_circ_72_1_012 /
machine_circ_79_1_012).  The pentagon file keeps the columns of the old PentagonScore v3 file it replaces.

One row per pid.  A pid can have more than one record in cog_merged (duplicate records, mostly PR).  Its photos are
taken together: the photos that were scored decide the score if they agree; if two scored photos disagree the score
is left missing (`*_photo_conflict` = 1), since the merge by pid cannot tell which record the scoring row belongs to.
A photo where the cropper found no drawing scores 0 (`machine_pent_cropped` = 0, no criteria
probabilities).  Pids with no scored photo are left out (the merge gives them missing).  `*_in_training` = 1 if the photo was used to
train the scorer or the cropper (its score is optimistic; leave it out of accuracy comparisons).

    python export_stata_scores.py [--cadas ~/Documents/CADAS/Data] [--only pentagon|circle]
"""
import os, argparse
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = {"DR": "DR_in", "CU": "CUBA_in", "PR": "PR_in"}
CIRCLE_SCORES = "circle/crop/cadas_crop_v2/scores.csv"   # main circle model since 2026-12-12 (v1: circle/crop/cadas_crop/)


def one_per_pid(g, score_col):
    """collapse one pid's rows: (score or None, conflict flag, photos used, scored rows)"""
    s = g[g[score_col].notna()].drop_duplicates("stem")
    vals = s[score_col].unique()
    if len(vals) == 0:
        return None, 0, s
    if len(vals) > 1:
        return None, 1, s
    return vals[0], 0, s


def pentagons(out):
    d = pd.read_csv(f"{HERE}/pentagon/crop/cadas_crop/scores.csv", dtype={"pid": str, "stem": str})
    d = d.dropna(subset=["pid"])
    for country, g0 in d.groupby("country"):
        rows = []
        for pid, g in g0.groupby("pid", sort=False):
            v, conflict, s = one_per_pid(g, "machine_012")
            if len(s) == 0:
                continue
            r = s.iloc[0]
            agree = conflict == 0
            rows.append(dict(
                pid=pid,
                pent_pic=";".join(x + ".jpg" for x in s.stem),
                c_32=r.attempt_code,
                machine_pent_score=(int(v == 2) if agree else None),
                machine_pent_012=(int(v) if agree else None),
                machine_pent_criterion_a=(int(r.criterion_a_pred) if agree and pd.notna(r.criterion_a_pred) else (0 if agree else None)),
                machine_pent_criterion_b=(int(r.criterion_b_pred) if agree and pd.notna(r.criterion_b_pred) else (0 if agree else None)),
                machine_pent_pass_prob=(round(float(r.pass_probability), 6) if agree and pd.notna(r.pass_probability) else None),
                machine_pent_cropped=int(r.cropped),
                machine_pent_in_training=int((s.in_scorer_labels.astype(int) | s.in_cropper_set.astype(int)).max()),
                machine_pent_n_photos=len(s),
                machine_pent_photo_conflict=conflict,
                machine_pent_model=r.machine_pent_model))
        res = pd.DataFrame(rows)
        for c in ["machine_pent_score", "machine_pent_012", "machine_pent_criterion_a", "machine_pent_criterion_b"]:
            res[c] = res[c].astype("Int64")
        p = f"{out}/{FOLDER[country]}/machine_pent_score_{country}.csv"
        res.to_csv(p, index=False)
        print(f"pentagon {country}: {len(res)} pids, scored {res.machine_pent_012.notna().sum()}, "
              f"conflict {res.machine_pent_photo_conflict.sum()}, in training {res.machine_pent_in_training.sum()} -> {p}")


def circles(out):
    d = pd.read_csv(f"{HERE}/{CIRCLE_SCORES}", dtype={"pid": str, "stem": str})
    d = d.dropna(subset=["pid"])
    model = d.machine_circ_model.dropna().iloc[0]
    for country, g0 in d.groupby("country"):
        per_item = []
        for item in ["72_1", "79_1"]:
            rows = []
            for pid, g in g0[g0["item"] == item].groupby("pid", sort=False):
                v, conflict, s = one_per_pid(g, "machine_012")
                if len(s) == 0:
                    continue
                tr = (s.in_scorer_labels.astype(int) | s.in_cropper_set.astype(int) | s.in_claude_labels.astype(int)).max()
                rows.append({"pid": pid,
                             f"machine_circ_{item}_012": (int(v) if conflict == 0 else None),
                             f"machine_circ_{item}_pic": ";".join(x + ".jpg" for x in s.stem),
                             f"machine_circ_{item}_in_training": int(tr),
                             f"machine_circ_{item}_conflict": conflict})
            t = pd.DataFrame(rows)
            if len(t):
                t[f"machine_circ_{item}_012"] = t[f"machine_circ_{item}_012"].astype("Int64")
                per_item.append(t.set_index("pid"))
        res = pd.concat(per_item, axis=1).reset_index()
        for c in [c for c in res.columns if c.endswith(("_in_training", "_conflict"))]:
            res[c] = res[c].astype("Int64")
        res["machine_circ_model"] = model
        p = f"{out}/{FOLDER[country]}/machine_circ_score_{country}.csv"
        res.to_csv(p, index=False)
        print(f"circle {country}: {len(res)} pids, 72_1 scored {res['machine_circ_72_1_012'].notna().sum()}, "
              f"79_1 scored {res['machine_circ_79_1_012'].notna().sum()}, "
              f"conflicts {int(res['machine_circ_72_1_conflict'].fillna(0).sum())}/{int(res['machine_circ_79_1_conflict'].fillna(0).sum())} -> {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadas", default=os.path.expanduser("~/Documents/CADAS/Data"))
    ap.add_argument("--only", choices=["pentagon", "circle"])
    a = ap.parse_args()
    if a.only != "circle": pentagons(a.cadas)
    if a.only != "pentagon": circles(a.cadas)
