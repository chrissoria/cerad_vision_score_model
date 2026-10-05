# PentagonScore Release: Where We Stopped

Paused 2026-10-04. The release folder was rebuilt for v3.0 later the same day. Nothing has been published anywhere. This file lists what exists
and the steps left to make `pentagon_score()` usable from a normal `pip install`.

## What exists

| Piece | Where | State |
| --- | --- | --- |
| Release weights | `pentagon/checkpoints/hf_release/` (`model.safetensors`, 346 MB; `config.json`; `README.md`) | Built from `pentagon_score_v3_4134.pt` (version 3.0); LoRA merged into the backbone. Not in git (checkpoints are ignored). |
| Export script | `export_pentagon_release.py` (repo root) | Uncommitted. Rebuilds the release folder from a checkpoint. |
| Model card | `pentagon/MODEL_CARD.md` | Uncommitted. Copied into the release folder as `README.md`. No licence line yet. |
| `pentagon_score()` | `cat-cog`, `src/catcog/pentagon.py`, on local `main` (commit `a3cbce8`, also branch `pentagon-score`) | Committed locally, **not pushed**. Version set to 0.3.0, changelog says "Unreleased". |
| Tests | `cat-cog/tests/test_pentagon.py` | 9 pass. They test the scoring logic only and do not download the model. |

`pentagon_score()` was checked against the research code on 1,920 pictures (80 raw
phone photos and 1,840 staged copies): identical scores and criteria, probabilities
within 0.0002.

It already works on this machine without Hugging Face:

```python
from catcog import pentagon_score   # with cat-cog/src on the path, or after `pip install -e`
results = pentagon_score("./photos/", local_dir="pentagon/checkpoints/hf_release")
```

## What is blocking

**Hugging Face upload was refused (403).** The saved token (named `catllm`) is a
fine-grained token that can write only to the personal account `chrissoria`, not to
the `CatLLM` organisation. The decisions already made were: repository
`CatLLM/pentagon-score`, private for now.

Pick one:

1. Give the token write access to `CatLLM` (or create a new token), then upload there.
2. Upload to `chrissoria/pentagon-score` now and move it to `CatLLM` later. Hugging
   Face keeps a redirect. `DEFAULT_MODEL_REPO` in `pentagon.py` and the links in the
   cat-cog README and model card would need the new name until it is moved.

## Steps left, in order

1. **Upload the release folder** (after the token is sorted):

   ```python
   from huggingface_hub import HfApi
   api = HfApi()
   api.create_repo("CatLLM/pentagon-score", repo_type="model", private=True)
   api.upload_folder(repo_id="CatLLM/pentagon-score", folder_path="pentagon/checkpoints/hf_release")
   api.create_tag("CatLLM/pentagon-score", tag="v3.0")
   ```

2. **Test the download path**: `pentagon_score("./photos/")` with no `local_dir`, on a
   few pictures, and compare with the `local_dir` result.
3. **Push cat-cog** `main` to GitHub. Do this after step 1, because the function's
   default repository does not exist until then.
4. **Release cat-cog 0.3.0 to PyPI**: set the date in `CHANGELOG.md`, build, upload.
5. **Commit in this repo**: `export_pentagon_release.py` and `pentagon/MODEL_CARD.md`.

## Decisions still open

- **Public or private.** The weights are trained on CADAS participant drawings. The
  repository stays private until redistribution is confirmed. While it is private,
  other cat-cog users need to be given access and a Hugging Face login.
- **Licence for the weights.** Not set. cat-cog is GPL-3.0-or-later; the DINOv2
  backbone is Apache-2.0.
- **Circle and cube.** Neither has been published. The same export script pattern
  would work for them once their checkpoints are retrained with upright images.
