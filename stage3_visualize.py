"""
Stage 3: Visualize Belt ROI + Anomaly Results
=============================================
Produces a 4-panel figure per image:
  [0] Original image
  [1] Belt ROI mask overlay (green)
  [2] Anomaly heatmap (jet colormap, masked to belt)
  [3] Annotated image (boxes color-coded by severity)

Also saves a JSON summary of detections.
"""

import argparse
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from stage2_anomaly import run_anomaly_detection


# ─────────────────────────────────────────────
# Color palette for severity
# ─────────────────────────────────────────────
SEVERITY_COLOR_BGR = {
    "HIGH"  : (0,   0,   255),   # red
    "MEDIUM": (0,  140,  255),   # orange
    "LOW"   : (0,  255,  255),   # yellow
}
SEVERITY_COLOR_RGB = {
    "HIGH"  : (255,  30,  30),
    "MEDIUM": (255, 150,   0),
    "LOW"   : (220, 220,   0),
}


# ─────────────────────────────────────────────
# Panel builders
# ─────────────────────────────────────────────

def panel_original(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def panel_belt_mask(img_bgr: np.ndarray, belt_mask: np.ndarray) -> np.ndarray:
    """Overlay semi-transparent green belt mask on the image."""
    overlay = img_bgr.copy()
    green   = np.zeros_like(img_bgr)
    green[:, :] = (0, 200, 0)    # BGR green
    alpha   = 0.35
    mask_3c = (belt_mask[:, :, None] > 0)
    overlay = np.where(mask_3c,
                       (overlay * (1 - alpha) + green * alpha).astype(np.uint8),
                       overlay)
    # Draw contour
    contours, _ = cv2.findContours(belt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def panel_heatmap(img_bgr: np.ndarray,
                  heatmap: np.ndarray,
                  belt_mask: np.ndarray,
                  roi_offset: tuple) -> np.ndarray:
    """
    Blend anomaly heatmap (jet) over the image, restricted to belt area.
    """
    x0, y0 = roi_offset
    roi_h, roi_w = heatmap.shape
    img_h, img_w = img_bgr.shape[:2]

    # Normalise heatmap to 0-255
    norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Full-image heatmap canvas
    full_hmap = np.zeros((img_h, img_w), dtype=np.uint8)
    full_hmap[y0:y0+roi_h, x0:x0+roi_w] = norm

    # Apply jet colormap
    hmap_color = cv2.applyColorMap(full_hmap, cv2.COLORMAP_JET)

    # Mask to belt only
    belt_3c  = (belt_mask[:, :, None] > 0)
    base_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    hmap_rgb = cv2.cvtColor(hmap_color, cv2.COLOR_BGR2RGB)
    alpha    = 0.6
    blended  = np.where(belt_3c,
                        (base_rgb * (1 - alpha) + hmap_rgb * alpha).astype(np.uint8),
                        base_rgb)
    return blended


def panel_annotated(img_bgr: np.ndarray,
                    anomaly_boxes: list) -> np.ndarray:
    """Draw bounding boxes on image, color-coded by severity."""
    out = img_bgr.copy()
    for box in anomaly_boxes:
        x, y, w, h = box["x"], box["y"], box["w"], box["h"]
        severity   = box["severity"]
        score      = box["score"]
        color      = SEVERITY_COLOR_BGR.get(severity, (0, 255, 0))

        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        label = f"{severity} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(out, label, (x + 2, y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────────────
# Main visualize function
# ─────────────────────────────────────────────

def visualize(result: dict, output_dir: Path) -> Path:
    """
    Build 4-panel figure from stage-2 result dict.
    Saves figure as <image_stem>_result.jpg + JSON summary.
    Returns path to saved figure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    img_bgr      = result["annotated_image"]
    belt_mask    = result["belt_mask"]
    heatmap      = result["heatmap"]
    roi_offset   = result["roi_offset"]
    anomaly_boxes = result["anomaly_boxes"]
    image_path   = Path(result["image_path"])
    belt_found   = result["belt_found"]
    belt_conf    = result["belt_conf"]

    # Build panels
    p0 = panel_original(img_bgr)
    p1 = panel_belt_mask(img_bgr, belt_mask)
    p2 = panel_heatmap(img_bgr, heatmap, belt_mask, roi_offset)
    p3 = panel_annotated(img_bgr, anomaly_boxes)

    # Compose figure
    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    fig.patch.set_facecolor("#1a1a2e")

    titles = [
        "Original Image",
        f"Belt ROI Mask  (conf={belt_conf:.2f})" if belt_found else "Belt ROI Mask  (not found)",
        "Anomaly Heatmap",
        f"Detections  ({len(anomaly_boxes)} anomalies)",
    ]
    panels = [p0, p1, p2, p3]

    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel)
        ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=8)
        ax.axis("off")

    # Legend for severity
    legend_elements = [
        mpatches.Patch(color=np.array(SEVERITY_COLOR_RGB["HIGH"])  / 255, label="HIGH"),
        mpatches.Patch(color=np.array(SEVERITY_COLOR_RGB["MEDIUM"])/ 255, label="MEDIUM"),
        mpatches.Patch(color=np.array(SEVERITY_COLOR_RGB["LOW"])   / 255, label="LOW"),
    ]
    axes[3].legend(handles=legend_elements, loc="upper right",
                   facecolor="#2a2a4a", labelcolor="white", fontsize=8)

    # Suptitle
    n_high   = sum(1 for b in anomaly_boxes if b["severity"] == "HIGH")
    n_medium = sum(1 for b in anomaly_boxes if b["severity"] == "MEDIUM")
    n_low    = sum(1 for b in anomaly_boxes if b["severity"] == "LOW")
    status   = "⚠ ANOMALY DETECTED" if anomaly_boxes else "✓ NO ANOMALY"
    suptitle = (f"{image_path.name}   |   {status}   |   "
                f"HIGH={n_high}  MEDIUM={n_medium}  LOW={n_low}")
    fig.suptitle(suptitle, color="white" if not anomaly_boxes else "#ff6b6b",
                 fontsize=12, fontweight="bold", y=1.01)

    plt.tight_layout()

    out_img  = output_dir / f"{image_path.stem}_result.jpg"
    plt.savefig(str(out_img), dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)

    # JSON summary
    summary = {
        "image"        : str(image_path),
        "belt_found"   : belt_found,
        "belt_conf"    : belt_conf,
        "n_anomalies"  : len(anomaly_boxes),
        "severity_counts": {"HIGH": n_high, "MEDIUM": n_medium, "LOW": n_low},
        "anomaly_boxes": anomaly_boxes,
    }
    out_json = output_dir / f"{image_path.stem}_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  Saved : {out_img}")
    print(f"  JSON  : {out_json}")
    return out_img


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 3: Visualize belt anomaly results")
    parser.add_argument("--image",   required=True, help="Path to input image (or directory)")
    parser.add_argument("--weights", required=True, help="Path to best.pt from stage1")
    parser.add_argument("--output",  default="results", help="Output directory")
    parser.add_argument("--conf",    type=float, default=0.25,  help="YOLO confidence")
    parser.add_argument("--thresh",  type=float, default=0.55,  help="Anomaly threshold")
    parser.add_argument("--patch",   type=int,   default=32,    help="Patch size")
    parser.add_argument("--stride",  type=int,   default=16,    help="Stride")
    parser.add_argument("--imgsz",   type=int,   default=640,   help="YOLO image size")
    args = parser.parse_args()

    image_input = Path(args.image)
    output_dir  = Path(args.output)

    # Accept a single image or a whole directory
    if image_input.is_dir():
        exts   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        images = [p for p in sorted(image_input.iterdir()) if p.suffix.lower() in exts]
    else:
        images = [image_input]

    print(f"\n{'='*60}")
    print(f"  Stage 3 — Visualization")
    print(f"  Images  : {len(images)}")
    print(f"  Weights : {args.weights}")
    print(f"  Output  : {output_dir.resolve()}")
    print(f"{'='*60}\n")

    for img_path in images:
        print(f"Processing: {img_path.name}")
        result = run_anomaly_detection(
            str(img_path), args.weights,
            conf=args.conf, anomaly_threshold=args.thresh,
            patch_size=args.patch, stride=args.stride, imgsz=args.imgsz
        )
        visualize(result, output_dir)

    print(f"\n✅ Done. Results saved to: {output_dir.resolve()}")
