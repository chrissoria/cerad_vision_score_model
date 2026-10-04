"""
Export a PentagonScore checkpoint as a self-contained release folder.

The training checkpoint is a pickled dict holding a DINOv2 backbone wrapped in
LoRA adapters plus six linear heads. For distribution the adapters are merged
into the backbone, so the result loads with plain `transformers` (no `peft`,
no download of `facebook/dinov2-base`), and the weights are written as
safetensors rather than pickle:

    <out_dir>/model.safetensors   backbone.* (merged) and heads.<name>.{weight,bias}
    <out_dir>/config.json         backbone config, head categories, preprocessing,
                                  threshold and score calibration

Example:
    python export_pentagon_release.py \
        --model_path ./pentagon/checkpoints/pentagon_score_v2_3804.pt \
        --out_dir ./pentagon/checkpoints/hf_release --version 2.0
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

import dinov2_pentagon_classifier as pentagon

engine = pentagon.engine


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    pentagon.configure_engine()
    model, checkpoint = engine.load_trained_model(args.model_path, torch.device("cpu"))
    if not checkpoint.get("exif_transpose", False):
        raise ValueError("Checkpoint predates the EXIF orientation fix; do not release it.")

    backbone = model.backbone.merge_and_unload() if "lora_r" in checkpoint else model.backbone
    tensors = {f"backbone.{name}": tensor.contiguous() for name, tensor in backbone.state_dict().items()}
    for head, classifier in model.classifiers.items():
        linear = classifier[1]  # (Dropout, Linear)
        tensors[f"heads.{head}.weight"] = linear.weight.detach().contiguous()
        tensors[f"heads.{head}.bias"] = linear.bias.detach().contiguous()

    config = {
        "model_type": "pentagon-score",
        "version": args.version,
        "source_checkpoint": Path(args.model_path).name,
        "backbone": "facebook/dinov2-base",
        "backbone_config": backbone.config.to_diff_dict(),
        "heads": {head: cfg["categories"] for head, cfg in checkpoint["dimension_config"].items()},
        "positive_category": {"drawing_present": "drawing", **pentagon.POSITIVE_CATEGORY},
        "preprocessing": {
            "exif_transpose": True,
            "resize_short_side": int(224 * 1.14),
            "center_crop": 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "score_rule": "min",
        "score_threshold": pentagon.DEFAULT_MIN_THRESHOLD,
        "score_calibration": checkpoint.get("score_calibration", {}),
        "training_notes": checkpoint.get("training_notes", ""),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt", "version": args.version})
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    size_mb = (out_dir / "model.safetensors").stat().st_size / 1e6
    print(f"Wrote {out_dir}/model.safetensors ({size_mb:.0f} MB, {len(tensors)} tensors) and config.json")


if __name__ == "__main__":
    main()
