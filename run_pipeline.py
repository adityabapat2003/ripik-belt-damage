"""
run_pipeline.py — Full Belt Damage Detection Pipeline
======================================================
Runs all 3 stages in sequence:

  Stage 1 : Train YOLOv8-seg on belt_roi labels
  Stage 2 : Infer belt mask + anomaly detection
  Stage 3 : Visualize and save results

Usage:
  # Train + infer + visualize on test set
  python run_pipeline.py --data data.yaml --test-images test/valid/images

  # Skip training (use existing weights)
  python run_pipeline.py --data data.yaml --test-images test/valid/images \\
                         --weights runs/segment/belt_roi_seg/weights/best.pt

  # Full options
  python run_pipeline.py \\
      --data        data.yaml \\
      --test-images path/to/images \\
      --weights     runs/segment/belt_roi_seg/weights/best.pt \\
      --epochs      50 \\
      --imgsz       640 \\
      --batch       -1 \\
      --model-size  s \\
      --conf        0.25 \\
      --thresh      0.55 \\
      --patch       32 \\
      --stride      16 \\
      --output      results
"""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Belt ROI Segmentation + Anomaly Detection Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Stage 1 args
    parser.add_argument("--data",       default="data.yaml",  help="Path to data.yaml")
    parser.add_argument("--epochs",     type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz",      type=int, default=640, help="Image size")
    parser.add_argument("--batch",      type=int, default=-1,  help="Batch size (-1=auto)")
    parser.add_argument("--model-size", default="s",
                        choices=["n","s","m","l","x"],
                        help="YOLOv8 model variant (n=fastest, x=most accurate)")
    parser.add_argument("--device", default="cpu", help="Device to train on: cpu or 0 (GPU)")

    # Shared
    parser.add_argument("--weights",    default=None,
                        help="Skip training — use existing weights (.pt). "
                             "If not provided, Stage 1 will train automatically.")

    # Stage 2/3 args
    parser.add_argument("--test-images", required=True,
                        help="Path to test images directory (or single image)")
    parser.add_argument("--conf",   type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--thresh", type=float, default=0.55, help="Anomaly score threshold (0–1)")
    parser.add_argument("--patch",  type=int,   default=32,   help="Anomaly patch size (pixels)")
    parser.add_argument("--stride", type=int,   default=16,   help="Anomaly patch stride")
    parser.add_argument("--output", default="results",        help="Output directory for results")

    args = parser.parse_args()

    # ── Stage 1: Training ─────────────────────────────────────────────────
    if args.weights:
        weights_path = Path(args.weights)
        if not weights_path.exists():
            print(f"❌ Weights not found at: {weights_path}")
            sys.exit(1)
        print(f"\n⏭  Skipping training — using existing weights: {weights_path}")
    else:
        print("\n" + "="*60)
        print("  STAGE 1 — Train Belt ROI Segmentation Model")
        print("="*60)
        from stage1_train import train
        weights_path = Path(train(
            data_yaml  = args.data,
            epochs     = args.epochs,
            imgsz      = args.imgsz,
            batch      = args.batch,
            model_size = args.model_size,
            device     = args.device,
        ))

    # ── Stage 2 + 3: Infer + Visualize ───────────────────────────────────
    print("\n" + "="*60)
    print("  STAGE 2+3 — Anomaly Detection + Visualization")
    print("="*60)

    from stage2_anomaly import run_anomaly_detection
    from stage3_visualize import visualize

    test_input = Path(args.test_images)
    output_dir = Path(args.output)

    if test_input.is_dir():
        exts   = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        images = sorted([p for p in test_input.iterdir() if p.suffix.lower() in exts])
    elif test_input.is_file():
        images = [test_input]
    else:
        print(f"❌ --test-images path not found: {test_input}")
        sys.exit(1)

    if not images:
        print(f"❌ No images found in: {test_input}")
        sys.exit(1)

    print(f"\nFound {len(images)} image(s) to process.")
    print(f"Weights : {weights_path}")
    print(f"Output  : {output_dir.resolve()}\n")

    all_summaries = []

    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {img_path.name}")
        result = run_anomaly_detection(
            str(img_path),
            str(weights_path),
            conf              = args.conf,
            anomaly_threshold = args.thresh,
            patch_size        = args.patch,
            stride            = args.stride,
            imgsz             = args.imgsz,
        )
        visualize(result, output_dir)

        all_summaries.append({
            "image"       : img_path.name,
            "belt_found"  : result["belt_found"],
            "belt_conf"   : result["belt_conf"],
            "n_anomalies" : len(result["anomaly_boxes"]),
            "anomalies"   : result["anomaly_boxes"],
        })

    # ── Final Summary ─────────────────────────────────────────────────────
    total     = len(all_summaries)
    flagged   = sum(1 for s in all_summaries if s["n_anomalies"] > 0)
    clean     = total - flagged
    high_cnt  = sum(
        sum(1 for b in s["anomalies"] if b["severity"] == "HIGH")
        for s in all_summaries
    )

    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"  Images processed : {total}")
    print(f"  Clean            : {clean}")
    print(f"  Anomaly detected : {flagged}")
    print(f"  HIGH severity    : {high_cnt} regions")
    print(f"  Results saved to : {output_dir.resolve()}")
    print(f"{'='*60}\n")

    import json
    master_json = output_dir / "pipeline_summary.json"
    with open(master_json, "w") as f:
        json.dump({
            "total": total, "clean": clean,
            "flagged": flagged, "high_severity_regions": high_cnt,
            "images": all_summaries
        }, f, indent=2)
    print(f"  Master summary   : {master_json}")


if __name__ == "__main__":
    main()
