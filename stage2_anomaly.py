"""
Stage 2: Anomaly Detection inside Belt ROI
==========================================
Uses the trained YOLOv8-seg model to:
  1. Detect and extract the belt_roi polygon mask
  2. Crop the belt region from the image
  3. Run unsupervised texture anomaly detection (GLCM + statistical analysis)
     inside the belt mask — no damage labels required
  4. Return anomaly heatmap + bounding boxes around flagged regions

Anomaly method:
  - Divide belt crop into overlapping patches
  - Extract texture features (LBP, variance, gradient energy) per patch
  - Patches that deviate > threshold from the mean profile are anomalies
  - Severity scored 0–1
"""

import argparse
import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from skimage.feature import local_binary_pattern
from skimage.filters import sobel


# ─────────────────────────────────────────────
# Texture feature extraction
# ─────────────────────────────────────────────

def extract_patch_features(patch_gray: np.ndarray) -> np.ndarray:
    """
    Extract a feature vector for a single grayscale patch.
    Returns: [lbp_mean, lbp_std, variance, gradient_energy, mean_intensity]
    """
    if patch_gray.size == 0:
        return np.zeros(5)

    # LBP texture
    lbp = local_binary_pattern(patch_gray, P=8, R=1, method="uniform")
    lbp_mean = float(np.mean(lbp))
    lbp_std  = float(np.std(lbp))

    # Intensity variance (smooth belt = low variance, damaged = high)
    variance = float(np.var(patch_gray))

    # Gradient energy (edges inside patch)
    edges = sobel(patch_gray.astype(float))
    grad_energy = float(np.mean(edges ** 2))

    # Mean intensity
    mean_int = float(np.mean(patch_gray))

    return np.array([lbp_mean, lbp_std, variance, grad_energy, mean_int])


def build_feature_map(roi_gray: np.ndarray, mask_2d: np.ndarray,
                      patch_size: int = 32, stride: int = 16):
    """
    Slide a window over the belt ROI, compute features per patch.

    Returns:
        positions  : list of (y, x) top-left corners (in roi_gray coords)
        features   : np.ndarray  shape (N, 5)
        valid_mask : bool array — True if patch is mostly inside belt mask
    """
    h, w = roi_gray.shape
    positions, features, valid_flags = [], [], []

    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            patch      = roi_gray[y:y+patch_size, x:x+patch_size]
            patch_mask = mask_2d[y:y+patch_size, x:x+patch_size]

            # Only process patches that are ≥50% inside the belt mask
            coverage = patch_mask.mean()
            valid    = coverage >= 0.5

            positions.append((y, x))
            features.append(extract_patch_features(patch))
            valid_flags.append(valid)

    return positions, np.array(features), np.array(valid_flags)


def compute_anomaly_scores(features: np.ndarray,
                           valid_flags: np.ndarray) -> np.ndarray:
    """
    Z-score based anomaly scoring.
    Score = mean absolute z-score across all feature dimensions for valid patches.
    Returns scores array (len = N), invalid patches get score = 0.
    """
    scores = np.zeros(len(features))
    valid_idx = np.where(valid_flags)[0]

    if len(valid_idx) < 5:
        return scores  # not enough belt area

    valid_feats = features[valid_idx]

    # Normalize each feature independently
    mean = valid_feats.mean(axis=0)
    std  = valid_feats.std(axis=0) + 1e-8

    z_scores = np.abs((valid_feats - mean) / std)
    anomaly  = z_scores.mean(axis=1)            # scalar per patch

    scores[valid_idx] = anomaly
    return scores


def scores_to_heatmap(positions, scores, roi_shape, patch_size=32):
    """
    Accumulate patch anomaly scores into a smooth heatmap (same size as ROI).
    """
    h, w = roi_shape
    heatmap = np.zeros((h, w), dtype=np.float32)
    count   = np.zeros((h, w), dtype=np.float32)

    for (y, x), score in zip(positions, scores):
        heatmap[y:y+patch_size, x:x+patch_size] += score
        count  [y:y+patch_size, x:x+patch_size] += 1

    count   = np.maximum(count, 1)
    heatmap = heatmap / count

    # Smooth
    heatmap = cv2.GaussianBlur(heatmap, (15, 15), 0)
    return heatmap


def find_anomaly_boxes(heatmap: np.ndarray, threshold: float):
    """
    Threshold heatmap → binary mask → find contours → return bounding boxes.
    Returns list of (x, y, w, h, mean_score) tuples in roi coordinates.
    """
    norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(norm, int(threshold * 255), 255, cv2.THRESH_BINARY)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 200:   # skip tiny noise
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        region_score = float(heatmap[y:y+bh, x:x+bw].mean())
        boxes.append((x, y, bw, bh, region_score))

    return boxes


# ─────────────────────────────────────────────
# Main inference function
# ─────────────────────────────────────────────

def run_anomaly_detection(
    image_path: str,
    weights: str,
    conf: float = 0.25,
    anomaly_threshold: float = 0.55,
    patch_size: int = 32,
    stride: int = 16,
    imgsz: int = 640,
):
    """
    Full Stage-2 inference on a single image.

    Returns dict with keys:
        image_path, belt_found, belt_conf, anomaly_boxes,
        heatmap (np.ndarray), roi_offset (x, y),
        annotated_image (np.ndarray, BGR)
    """
    image_path = Path(image_path)
    assert image_path.exists(), f"Image not found: {image_path}"

    img_bgr = cv2.imread(str(image_path))
    assert img_bgr is not None, f"Could not read image: {image_path}"

    img_h, img_w = img_bgr.shape[:2]

    # ── Step 1: YOLOv8-seg inference → belt mask ─────────────────────────
    model   = YOLO(weights)
    results = model.predict(img_bgr, conf=conf, imgsz=imgsz, verbose=False)
    result  = results[0]

    belt_found = False
    belt_mask  = np.zeros((img_h, img_w), dtype=np.uint8)
    belt_conf  = 0.0

    if result.masks is not None and len(result.masks) > 0:
        # Use the highest-confidence belt_roi detection
        best_idx  = int(result.boxes.conf.argmax())
        belt_conf = float(result.boxes.conf[best_idx])

        # Polygon mask → binary image mask (full resolution)
        poly = result.masks.xy[best_idx]            # shape (N, 2)
        poly = poly.astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(belt_mask, [poly], 255)
        belt_found = True

    # ── Step 2: Crop bounding box of belt mask ────────────────────────────
    if belt_found:
        ys, xs = np.where(belt_mask > 0)
        if len(ys) == 0:
            belt_found = False

    if not belt_found:
        # Fallback: use entire image
        x0, y0, x1, y1 = 0, 0, img_w, img_h
        belt_mask[:] = 255
    else:
        x0 = max(int(xs.min()) - 5, 0)
        y0 = max(int(ys.min()) - 5, 0)
        x1 = min(int(xs.max()) + 5, img_w)
        y1 = min(int(ys.max()) + 5, img_h)

    roi_bgr   = img_bgr  [y0:y1, x0:x1]
    roi_mask  = belt_mask[y0:y1, x0:x1]
    roi_gray  = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # ── Step 3: Texture anomaly detection inside ROI ──────────────────────
    positions, features, valid_flags = build_feature_map(
        roi_gray, roi_mask, patch_size=patch_size, stride=stride
    )
    scores  = compute_anomaly_scores(features, valid_flags)
    heatmap = scores_to_heatmap(positions, scores, roi_gray.shape, patch_size)

    # ── Step 4: Find anomaly bounding boxes ───────────────────────────────
    boxes_roi = find_anomaly_boxes(heatmap, anomaly_threshold)

    # Translate ROI-local boxes back to full-image coordinates
    anomaly_boxes = []
    for (bx, by, bw, bh, score) in boxes_roi:
        anomaly_boxes.append({
            "x": bx + x0, "y": by + y0,
            "w": bw,       "h": bh,
            "score": round(score, 4),
            "severity": "HIGH" if score > 0.75 else "MEDIUM" if score > 0.55 else "LOW"
        })

    return {
        "image_path"      : str(image_path),
        "belt_found"      : belt_found,
        "belt_conf"       : round(belt_conf, 4),
        "anomaly_boxes"   : anomaly_boxes,
        "heatmap"         : heatmap,
        "roi_offset"      : (x0, y0),
        "roi_shape"       : roi_gray.shape,
        "belt_mask"       : belt_mask,
        "annotated_image" : img_bgr.copy(),   # visualization fills this in stage3
    }


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2: Anomaly detection in belt ROI")
    parser.add_argument("--image",   required=True, help="Path to input image")
    parser.add_argument("--weights", required=True, help="Path to best.pt from stage1")
    parser.add_argument("--conf",    type=float, default=0.25,  help="YOLO confidence threshold")
    parser.add_argument("--thresh",  type=float, default=0.55,  help="Anomaly score threshold (0-1)")
    parser.add_argument("--patch",   type=int,   default=32,    help="Patch size for texture analysis")
    parser.add_argument("--stride",  type=int,   default=16,    help="Patch stride")
    parser.add_argument("--imgsz",   type=int,   default=640,   help="YOLO inference image size")
    args = parser.parse_args()

    result = run_anomaly_detection(
        args.image, args.weights,
        conf=args.conf, anomaly_threshold=args.thresh,
        patch_size=args.patch, stride=args.stride, imgsz=args.imgsz
    )

    print(f"\nBelt found   : {result['belt_found']} (conf={result['belt_conf']})")
    print(f"Anomaly boxes: {len(result['anomaly_boxes'])}")
    for i, b in enumerate(result['anomaly_boxes']):
        print(f"  [{i+1}] x={b['x']} y={b['y']} w={b['w']} h={b['h']} "
              f"score={b['score']} severity={b['severity']}")
