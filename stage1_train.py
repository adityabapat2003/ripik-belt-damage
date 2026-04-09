"""
Stage 1: Train YOLOv8-seg on belt_roi labels
=============================================
Trains a YOLOv8 segmentation model to detect and mask the belt ROI.
Output: best.pt saved under runs/segment/belt_roi_seg/weights/
"""

import argparse
import os
from pathlib import Path
from ultralytics import YOLO


def train(data_yaml: str, epochs: int, imgsz: int, batch: int, model_size: str, device: str = "cpu"):
    """
    Train YOLOv8 segmentation model.

    Args:
        data_yaml : path to your data.yaml
        epochs    : number of training epochs
        imgsz     : input image size (square)
        batch     : batch size (-1 = auto)
        model_size: yolov8 variant — n / s / m / l / x
    """
    data_yaml = Path(data_yaml).resolve()
    assert data_yaml.exists(), f"data.yaml not found at {data_yaml}"

    # Load pretrained YOLOv8-seg backbone (downloads automatically on first run)
    model = YOLO(f"yolov8{model_size}-seg.pt")

    print(f"\n{'='*60}")
    print(f"  Stage 1 — Belt ROI Segmentation Training")
    print(f"  data      : {data_yaml}")
    print(f"  model     : yolov8{model_size}-seg")
    print(f"  epochs    : {epochs}")
    print(f"  imgsz     : {imgsz}")
    print(f"  batch     : {batch}")
    print(f"{'='*60}\n")

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name="belt_roi_seg",
        project="runs/segment",
        patience=20,            # early stopping
        save=True,
        plots=True,
        verbose=True,
        device="cpu",
    )

    best_weights = Path("runs/segment/belt_roi_seg/weights/best.pt")
    print(f"\n✅ Training complete.")
    print(f"   Best weights : {best_weights.resolve()}")
    print(f"   Next step    : python stage2_anomaly.py --weights {best_weights}")

    return str(best_weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8-seg for belt_roi")
    parser.add_argument("--data",       default="data.yaml",  help="Path to data.yaml")
    parser.add_argument("--epochs",     type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz",      type=int, default=640, help="Image size")
    parser.add_argument("--batch",      type=int, default=-1,  help="Batch size (-1=auto)")
    parser.add_argument("--model-size", default="s",
                        choices=["n","s","m","l","x"],
                        help="YOLOv8 model size (n=nano … x=xlarge)")
    args = parser.parse_args()

    train(args.data, args.epochs, args.imgsz, args.batch, args.model_size)
