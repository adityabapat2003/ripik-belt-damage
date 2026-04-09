# Belt Damage Detection Pipeline

Unsupervised anomaly detection for conveyor belts — **no damage labels needed**.

---

## How it works

```
Raw Images + belt_roi labels
         │
         ▼
  ┌─────────────────────────────┐
  │  Stage 1: YOLOv8-seg        │  ← Trains on your existing belt_roi polygon labels
  │  Train belt segmentation    │    Output: best.pt
  └─────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────┐
  │  Stage 2: Anomaly Detection │  ← Extracts belt mask → patches → LBP + gradient
  │  Texture analysis in ROI    │    No damage labels needed
  └─────────────────────────────┘
         │
         ▼
  ┌─────────────────────────────┐
  │  Stage 3: Visualization     │  ← 4-panel: original | mask | heatmap | detections
  │  Heatmap + bounding boxes   │    JSON summary per image
  └─────────────────────────────┘
```

---

## Project structure

```
belt_pipeline/
├── data.yaml              ← your existing dataset config
├── stage1_train.py        ← trains YOLOv8-seg on belt_roi
├── stage2_anomaly.py      ← texture anomaly detection in belt mask
├── stage3_visualize.py    ← 4-panel visualization + JSON output
├── run_pipeline.py        ← runs all 3 stages end-to-end
└── README.md
```

---

## Setup

```bash
pip install ultralytics opencv-python scikit-image matplotlib numpy
```

---

## Usage

### Option A — Full pipeline (train + infer + visualize)

```bash
python run_pipeline.py \
    --data        data.yaml \
    --test-images test/valid/images \
    --epochs      50 \
    --model-size  s \
    --output      results
```

### Option B — Skip training (use existing weights)

```bash
python run_pipeline.py \
    --data        data.yaml \
    --test-images test/valid/images \
    --weights     runs/segment/belt_roi_seg/weights/best.pt \
    --output      results
```

### Option C — Run individual stages

```bash
# Stage 1 only: train
python stage1_train.py --data data.yaml --epochs 50 --model-size s

# Stage 2 only: infer anomaly on one image
python stage2_anomaly.py \
    --image   path/to/image.jpg \
    --weights runs/segment/belt_roi_seg/weights/best.pt

# Stage 3 only: visualize a folder
python stage3_visualize.py \
    --image   test/valid/images \
    --weights runs/segment/belt_roi_seg/weights/best.pt \
    --output  results
```

---

## All arguments

| Argument | Default | Description |
|---|---|---|
| `--data` | `data.yaml` | Path to your data.yaml |
| `--epochs` | `50` | Training epochs |
| `--imgsz` | `640` | Image size for YOLO |
| `--batch` | `-1` | Batch size (-1 = auto) |
| `--model-size` | `s` | `n` nano, `s` small, `m` medium, `l` large, `x` xlarge |
| `--weights` | None | Skip training, use existing `.pt` |
| `--test-images` | required | Test image folder or single file |
| `--conf` | `0.25` | YOLO confidence for belt detection |
| `--thresh` | `0.55` | Anomaly score threshold (0–1) |
| `--patch` | `32` | Patch size in pixels for texture analysis |
| `--stride` | `16` | Stride for sliding window |
| `--output` | `results` | Output directory |

---

## Output files

For each image `foo.jpg`:

| File | Description |
|---|---|
| `results/foo_result.jpg` | 4-panel visualization figure |
| `results/foo_summary.json` | Anomaly boxes + severity + scores |
| `results/pipeline_summary.json` | Aggregate stats across all images |

---

## Anomaly detection details

The texture analysis inside the belt mask uses three features per patch:

| Feature | Detects |
|---|---|
| **LBP (Local Binary Pattern)** | Surface texture changes — cracks, tears |
| **Pixel variance** | Bright/dark spots — burns, stains |
| **Gradient energy (Sobel)** | Sharp edges inside belt — cuts, foreign objects |

Patches are scored by their z-score deviation from the belt's mean texture profile.
No healthy/damaged label needed — anomaly = deviation from the belt's own baseline.

### Severity thresholds

| Severity | Score range |
|---|---|
| HIGH | > 0.75 |
| MEDIUM | 0.55 – 0.75 |
| LOW | < 0.55 |

Adjust `--thresh` to control sensitivity. Lower = more sensitive (more detections).

---

## Tips

- **Model size**: Start with `s` (small). Use `m` or `l` if belt segmentation is inaccurate.
- **Anomaly threshold**: If too many false positives → increase `--thresh` (e.g., 0.65). If missing real damage → decrease (e.g., 0.45).
- **Patch size**: Use `--patch 16` for high-resolution images to catch finer defects.
- **Training epochs**: 50 is usually enough. Monitor `runs/segment/belt_roi_seg/` plots.
