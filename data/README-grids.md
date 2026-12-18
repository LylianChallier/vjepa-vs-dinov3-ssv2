# recvis_project_d: SSv2 features (DINOv3 / V-JEPA 2.1)

Frozen features of Something-Something-V2 (SSv2) from two image/video backbones at two sizes.
All features are **last-layer tokens after the final norm**, stored as **float16** `.npy`.

```
README.md     this file
SHA256SUMS    checksums of every file in this part (check with: sha256sum -c SHA256SUMS)
splits/       train.csv, val.csv, grid_train.csv, grid_val.csv, labels.json
features/     <size>/<split>/<key>.npy
code/         extraction code (see "Reproduce"; in the pooled part only)
```

## ⚠️ Size: please read before downloading

The features are **~115 GB** in total, shared as two gzip-compressed tar files with one download link each
(float16 arrays barely compress: gzip saves only ~7%).

| part | content | download | extracted |
|---|---|---|---|
| `ssv2_features_pooled.tar.gz` | README, splits, code, `features/{vitb,vitl}/{train,val}/` | ~49 GB | 52.9 GB |
| `ssv2_features_grids.tar.gz` | README, splits, `features/vitb/{grid_train,grid_val}/` | ~57 GB | 61.6 GB |

Extract with one command (nothing to install; works on Linux, macOS and Windows 10/11 with the built-in
`tar` in PowerShell, or with 7-Zip):

```bash
tar -xzf ssv2_features_pooled.tar.gz    # -> folder ssv2_features_pooled/
tar -xzf ssv2_features_grids.tar.gz     # -> folder ssv2_features_grids/
```

Both parts have the same layout, so merging the contents of the two folders gives the full tree.
Check a download with `sha256sum -c SHA256SUMS` inside the extracted folder.

- **Please avoid storing them on your personal computer.** Work on a machine with enough disk (cluster,
  lab server, cloud VM) and keep a single copy per team.
- **Only download the part you need.** The pooled part is enough for the linear probes; the grids part
  is only for the specific heads, embedding plots and qualitative analysis.
- **Extracting needs free space for the archive and its contents** (about 2x the part size): delete the
  `.tar.gz` once extracted. Every key is then a separate `.npy` file, so you can also delete the keys you do not use
  (a pooled key is 1 to 5.5 GB for train and 0.15 to 0.8 GB for val; all pooled ViT-B: 22.6 GB, all pooled
  ViT-L: 30.2 GB; a grid key is 1.4 to 11 GB).
- **Do not load whole files into RAM:** open them with `np.load(path, mmap_mode="r")` and index the rows
  or keys you need (see "Loading").

## Backbones

| size | DINOv3 (image)                  | V-JEPA 2.1 (video)                                 | D    |
|------|---------------------------------|----------------------------------------------------|------|
| vitb | dinov3_vitb16 (LVD-1689M)       | vjepa2_1_vit_base_384 (distilled from ViT-G)       | 768  |
| vitl | dinov3_vitl16 (LVD-1689M)       | vjepa2_1_vit_large_384 (distilled from ViT-G)      | 1024 |

Hugging Face checkpoints, pinned to these snapshots:

| model | repo | revision |
|---|---|---|
| DINOv3 ViT-B/16 | `facebook/dinov3-vitb16-pretrain-lvd1689m` | `5931719e67bbdb9737e363e781fb0c67687896bc` |
| DINOv3 ViT-L/16 | `facebook/dinov3-vitl16-pretrain-lvd1689m` | `ea8dc2863c51be0a264bab82070e3e8836b02d51` |
| V-JEPA 2.1 ViT-B/16 | `apiantonio/vjepa2.1-vit-base-384` | `ea7765861aa689985c593727725afa378fc87492` |
| V-JEPA 2.1 ViT-L/16 | `apiantonio/vjepa2.1-vit-large-384` | `d6cfdbdd818754f22eaa72e5320d97724765f099` |

Both use 16x16 patches; V-JEPA groups frames in tubelets of 2. The V-JEPA 2.1 weights are a
transformers port of Meta's official checkpoints (the port reports bit-exact parity with
`facebookresearch/vjepa2`). V-JEPA 2.1 has two tokenizers: the video path (Conv3d, tubelet 2,
`video_mod_embed`) and the image path (Conv3d with tubelet 1, `img_mod_embed`), selected when the
input has T=1. Only the encoder is used (no predictor). DINOv3 has 1 CLS + 4 register tokens;
the registers are dropped, the CLS is kept as `dinov3_frame_cls`.

## Preprocessing (identical for every variant)

- **16 frames sampled uniformly over the whole video**:
  `frame_idx = np.round(np.linspace(0, n_frames - 1, 16)).astype(int)` (first and last frame included;
  `n_frames` = number of decoded frames; indices repeat for videos shorter than 16 frames).
- Short side resized to 256 (bilinear, antialias, `torch.nn.functional.interpolate`), centre crop 256x256,
  rounded back to uint8, then ImageNet mean/std `(0.485, 0.456, 0.406) / (0.229, 0.224, 0.225)`.
- 256 px gives a 16x16 patch grid for both backbones (V-JEPA 2.1 RoPE is interpolated from its
  384 px / 24x24 pre-training grid, as in the official code).
- Inference: fp16 autocast with SDPA attention (`torch.compile`d). Checked against fp32: pooled
  features cos >= 0.9999, min per-token cos >= 0.998. Pooling (spatial mean) is done in fp32 and cast to fp16.
- Videos decoded with PyAV (FFmpeg).

## Splits

- `splits/train.csv` (168,913 clips), `splits/val.csv` (24,777 clips): the official SSv2 splits,
  in the order of the official `train.json` / `validation.json`.
- `splits/grid_train.csv` (1,740 = 10 per class), `splits/grid_val.csv` (870 = 5 per class):
  class-stratified random subsets (seed 0) of train / val, sorted by (label, video_id), with full spatial
  grids (ViT-B only). Column `train_row` / `val_row` gives the row of the clip in `train.csv` / `val.csv`.
- `splits/labels.json`: label index (string key `"0"`..`"173"`) -> class template, from the official `labels.json`.

CSV columns: `row, video_id, label, template, placeholders` (placeholders joined by `|`; grid CSVs
also have `train_row`/`val_row`).

**Row i of every feature file corresponds to row i of the split CSV.**

## Files: `features/<size>/<split>/<key>.npy`

Two kinds of features, with the same key names:

- **Pooled features** (train, val; ViT-B and ViT-L): the 16x16 patch tokens of each frame (or tubelet)
  are averaged into one D-dimensional vector. Small; use these for the linear probes.
- **Full features** (grid_train, grid_val; ViT-B only): the 16x16 patch tokens are kept, no spatial
  pooling. Large; only for a small subset of the dataset. Use these for specific heads, embedding plots
  and qualitative analysis.

### Pooled features: `features/{vitb,vitl}/{train,val}/`

| key | shape | what |
|---|---|---|
| `dinov3_frame` | [N, 16, D] | DINOv3 on each frame alone, spatial mean of patch tokens |
| `dinov3_frame_cls` | [N, 16, D] | DINOv3 CLS token per frame |
| `vjepa_img_frame` | [N, 16, D] | V-JEPA 2.1 image path (image tokenizer, T=1) on each frame alone, spatial mean |
| `vjepa_clip` | [N, 8, D] | V-JEPA 2.1 video path on the 16-frame clip, spatial mean per tubelet (tubelet j = frames 2j, 2j+1) |
| `vjepa_clip_rev` | [N, 8, D] | same on the time-reversed clip (tubelets in input order, i.e. reversed time) |
| `vjepa_clip_shuf` | [N, 8, D] | same on the clip with frames in order `perm` |
| `vjepa_clip_stride` | [N, 4, D] | same on the 8 frames 0, 2, ..., 14 |

### Full features: `features/vitb/{grid_train,grid_val}/`

Patch grids in (row, col) order: patch (r, c) covers pixels [16r:16r+16, 16c:16c+16] of the 256x256 crop.

| key | shape | what |
|---|---|---|
| `dinov3_frame` | [N, 16, 16, 16, 768] | (frame, row, col, D): DINOv3 patch tokens per frame |
| `vjepa_img_frame` | [N, 16, 16, 16, 768] | (frame, row, col, D): V-JEPA 2.1 image-path patch tokens per frame |
| `vjepa_clip` | [N, 8, 16, 16, 768] | (tubelet, row, col, D): V-JEPA 2.1 video-path tokens |
| `vjepa_clip_rev` | [N, 8, 16, 16, 768] | same on the time-reversed clip |
| `vjepa_clip_shuf` | [N, 8, 16, 16, 768] | same on the clip with frames in order `perm` |
| `vjepa_clip_stride` | [N, 4, 16, 16, 768] | same on the 8 frames 0, 2, ..., 14 |

Spatially averaging a full feature over (row, col) gives the pooled one (up to fp16 rounding: the grid
splits were extracted in a separate pass). There is no `dinov3_frame_cls` in the grid splits: take it
from `features/vitb/{train,val}/` (match rows by `video_id`, or use `train_row`/`val_row` of the grid CSV).

### Per-clip metadata (every split, in every `<size>/<split>/` folder)

| key | shape | what |
|---|---|---|
| `label`, `video_id` | [N] | class index (see `labels.json`), SSv2 video id |
| `perm` | [N, 16] | frame permutation used for `vjepa_clip_shuf`, fixed per clip: `np.random.default_rng(video_id).permutation(16)` |
| `frame_idx`, `n_frames` | [N, 16], [N] | sampled source frame indices, number of frames in the video |
| `row`, `ok` | [N] | row in the split CSV, decode success (all true) |

## Notes

The native V-JEPA clip feature of the project ("mean-pooled clip") is `vjepa_clip.mean(1)` on the pooled files.

Per-frame features can be reordered offline, since each frame is encoded alone:
`reversed = x[:, ::-1]`, `shuffled = x[np.arange(N)[:, None], perm]` (same order as `vjepa_clip_shuf`),
`strided = x[:, ::2]` (same frames as `vjepa_clip_stride`). Only the V-JEPA clip path needed extra passes.

## Loading

```python
import numpy as np, json
root = "features/vitl"
x = np.load(f"{root}/train/dinov3_frame.npy", mmap_mode="r")  # [N, 16, 1024] float16
y = np.load(f"{root}/train/label.npy")
labels = json.load(open("splits/labels.json"))                 # labels[str(y[i])] -> template

g = np.load("features/vitb/grid_val/dinov3_frame.npy", mmap_mode="r")  # [870, 16, 16, 16, 768] float16
```

## Sizes

| | clips (train / val) | train | val |
|---|---|---|---|
| pooled vitb | 168,913 / 24,777 | 19.7 GB | 2.9 GB |
| pooled vitl | 168,913 / 24,777 | 26.3 GB | 3.9 GB |
| full vitb (grid) | 1,740 / 870 | 41.1 GB | 20.5 GB |

## Reproduce

Environment: `/storage/fcendra/envs/recvis_d` (venv on top of conda env `recvis-fall26`: torch 2.11 + cu128,
transformers 5.23, PyAV 18.1); models in `HF_HOME=/storage/fcendra/hf_cache`.

```bash
code/download.sh                                       # SSv2 archive parts + labels -> dataset/
cd dataset && cat 20bn-something-something-v2-?? | tar -xzf - && cd ..
python -I code/make_splits.py                          # splits/
python -I code/extract.py bench --write_config         # throughput per model / micro-batch -> code/batch_config.json
setsid nohup code/run_all.sh > logs/run_all.log 2>&1 & # all splits, one process per GPU, resumable
python -I code/extract.py check --split val            # sanity checks (also run at the end of run_all.sh)
```

Measured cost (RTX A6000, fp16 + SDPA, `torch.compile`; GPU memory is not the limit: throughput
saturates at micro-batches of 8-32 clips using < 6 GiB, see `logs/bench_*.log`):

| size | pass | clips/s/GPU | GPU time, train+val (193,690 clips) |
|---|---|---|---|
| vitb | DINOv3 (16 frames) | 93.9 | 34 min |
| vitb | V-JEPA image path (16 frames) | 91.5 | 35 min |
| vitb | V-JEPA clip + rev + shuf (3 x 16 frames) | 47.6 | 68 min |
| vitb | V-JEPA stride (8 frames) | 314 | 10 min |
| vitl | DINOv3 (16 frames) | 30.1 | 107 min |
| vitl | V-JEPA image path (16 frames) | 30.5 | 106 min |
| vitl | V-JEPA clip + rev + shuf (3 x 16 frames) | 16.5 | 196 min |
| vitl | V-JEPA stride (8 frames) | 108 | 30 min |

End to end (decode + both sizes) ~5.3 clips/s per GPU, i.e. ~5 h for train+val on 2 GPUs; the grid
splits (ViT-B only) take a few minutes, bounded by disk writes.

`extract.py run` writes into memmapped `.npy` files created by `extract.py init`; progress is saved in
`logs/state/` so an interrupted run resumes where it stopped. One process per GPU takes a contiguous
shard of each split and runs both sizes on it, so each video is decoded once.
