"""
Zero-shot second opinion for PentagonScore from a small vision-language model.

Asks an untrained Qwen3-VL model a handful of simple questions about each
labeled pentagon photo and records the probability of each answer, read from the
first-token logits (one forward pass per question, no text generation).

Because the model is never trained on these images, every labeled row -- the
training pool and the holdout alike -- is test data for it.

Example:
    python qwen_zero_shot_pentagon.py --mode run \
        --labels_csv ./pentagon/train_data.csv ./pentagon/test_data.csv \
        --out_csv ./pentagon/eval/qwen_zero_shot/answers.csv
    python qwen_zero_shot_pentagon.py --mode summarize \
        --out_csv ./pentagon/eval/qwen_zero_shot/answers.csv
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"

# Not every page carries the printed stimulus: some participants copied it onto plain paper.
CONTEXT = ("This is a photo from a drawing test in which a person copies a figure of two "
           "overlapping pentagons by hand. On some pages the original figure is printed near "
           "the top; a printed figure is not the person's drawing. ")

# name -> (question, label column, label value that means "yes")
YES_NO_QUESTIONS = {
    "page_visible": ("Is a sheet of paper visible in this photo? Answer Yes or No.", None, None),
    "hand_drawing": (CONTEXT + "Ignoring any printed figure, did someone draw anything on the "
                     "page by hand? Answer Yes or No.", "drawing_present", "drawing"),
    "two_shapes": (CONTEXT + "Ignoring any printed figure, are there exactly two hand-drawn "
                   "shapes? Answer Yes or No.", "two_shapes", "two_shapes"),
    "overlapping": (CONTEXT + "Ignoring any printed figure, do the hand-drawn shapes overlap or "
                    "cross each other? Answer Yes or No.", "overlapping", "overlapping"),
    "center_four": (CONTEXT + "Look at the region where the two hand-drawn shapes overlap. Does "
                    "that region have exactly four sides? Answer Yes or No.", "center_four", "center_four"),
}

SHAPE_QUESTION = (CONTEXT + "Ignoring any printed figure, what did the person draw by hand?\n"
                  "A. pentagons (five-sided shapes)\nB. squares or rectangles\nC. circles or ovals\n"
                  "D. something else\nE. nothing was drawn\nAnswer with one letter.")
SHAPE_OPTIONS = ["A", "B", "C", "D", "E"]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_upright(row, staged_dir: str, max_side: int) -> Image.Image:
    """Prefer the staged upright copy (local, already downscaled); else the original."""
    staged = Path(staged_dir) / f"{Path(row['filename']).stem}__rot0.jpg"
    path = staged if staged.exists() else Path(row["image"])
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def first_token_ids(tokenizer, words):
    ids = set()
    for word in words:
        for variant in (word, word.lower(), word.upper()):
            ids.add(tokenizer.encode(variant, add_special_tokens=False)[0])
    return sorted(ids)


@torch.no_grad()
def next_token_probs(model, processor, image, question, device):
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": question}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(device)
    logits = model(**inputs).logits[0, -1].float()
    return torch.softmax(logits, dim=-1).cpu()


def run(args):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = get_device()
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    print(f"Device: {device}, dtype: {dtype}")
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForImageTextToText.from_pretrained(args.model_id, torch_dtype=dtype).to(device).eval()

    tok = processor.tokenizer
    yes_ids, no_ids = first_token_ids(tok, ["Yes"]), first_token_ids(tok, ["No"])
    option_ids = [first_token_ids(tok, [o]) for o in SHAPE_OPTIONS]

    labels = pd.concat([pd.read_csv(p, dtype=str).assign(source=Path(p).stem) for p in args.labels_csv])
    labels = labels.fillna("").drop_duplicates("filename").reset_index(drop=True)
    if args.limit:
        labels = labels.sample(n=min(args.limit, len(labels)), random_state=0).reset_index(drop=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out_csv, dtype=str)["filename"]) if out_csv.exists() else set()

    for i, row in labels.iterrows():
        if row["filename"] in done:
            continue
        try:
            image = load_upright(row, args.staged_dir, args.max_side)
        except FileNotFoundError:
            print(f"  missing image, skipped: {row['filename']}")
            continue
        answers = {"filename": row["filename"], "source": row["source"]}
        for name, (question, _, _) in YES_NO_QUESTIONS.items():
            probs = next_token_probs(model, processor, image, question, device)
            p_yes, p_no = probs[yes_ids].sum().item(), probs[no_ids].sum().item()
            answers[f"{name}_p_yes"] = round(p_yes / (p_yes + p_no + 1e-12), 5)
            answers[f"{name}_mass"] = round(p_yes + p_no, 4)   # how much of the answer was Yes/No at all
        probs = next_token_probs(model, processor, image, SHAPE_QUESTION, device)
        option_p = np.array([probs[ids].sum().item() for ids in option_ids])
        option_p = option_p / (option_p.sum() + 1e-12)
        for option, p in zip(SHAPE_OPTIONS, option_p):
            answers[f"shape_p_{option}"] = round(float(p), 5)
        answers["shape_answer"] = SHAPE_OPTIONS[int(option_p.argmax())]
        pd.DataFrame([answers]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(labels)} images", flush=True)
    print(f"Answers written to: {out_csv}")


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def summarize(args):
    answers = pd.read_csv(args.out_csv, dtype={"filename": str})
    labels = pd.concat([pd.read_csv(p, dtype=str) for p in args.labels_csv]).fillna("").drop_duplicates("filename")
    df = answers.merge(labels, on="filename", how="left")
    print(f"{len(df)} images answered")

    rows = []
    for name, (_, column, yes_value) in YES_NO_QUESTIONS.items():
        if column is None:
            continue
        d = df[df[column] != ""]
        y = (d[column] == yes_value).astype(int)
        pred = (d[f"{name}_p_yes"] >= 0.5).astype(int)
        majority = max(y.mean(), 1 - y.mean())
        negatives = y == 0
        rows.append({"question": name, "n": len(d), "negatives": int(negatives.sum()),
                     "majority_%": round(100 * majority, 1),
                     "accuracy_%": round(100 * (pred == y).mean(), 1),
                     "gain": round(100 * ((pred == y).mean() - majority), 1),
                     "neg_recall": f"{int((pred[negatives] == 0).sum())}/{int(negatives.sum())}",
                     "pos_recall": f"{int((pred[~negatives] == 1).sum())}/{int((~negatives).sum())}",
                     "auc": round(auc(y, d[f"{name}_p_yes"]), 3)})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nImages where no page was seen (page_visible p_yes < 0.5):")
    print(df.loc[df["page_visible_p_yes"] < 0.5, ["filename", "page_visible_p_yes", "drawing_present"]]
          .to_string(index=False) or "  none")

    print("\nShape answer by label (rows: label, columns: model's answer):")
    df["label_group"] = np.select(
        [df["drawing_present"] == "no_drawing",
         (df["5_sides_left"] == "five_sides") & (df["5_sides_right"] == "five_sides"),
         (df["5_sides_left"] != "") | (df["5_sides_right"] != "")],
        ["no drawing", "both five-sided", "a shape not five-sided"], default="not two shapes")
    print(pd.crosstab(df["label_group"], df["shape_answer"]).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["run", "summarize"], default="run")
    parser.add_argument("--labels_csv", nargs="+",
                        default=["./pentagon/train_data.csv", "./pentagon/test_data.csv"])
    parser.add_argument("--out_csv", default="./pentagon/eval/qwen_zero_shot/answers.csv")
    parser.add_argument("--staged_dir", default="./pentagon/augmented_images")
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--max_side", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0, help="Answer only a random sample of this many images")
    args = parser.parse_args()
    run(args) if args.mode == "run" else summarize(args)


if __name__ == "__main__":
    main()
