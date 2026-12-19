from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ml.data import load_pairs, resize_slice, restore_mask
from app.ml.model import build_unet


def _hd95(prediction: np.ndarray, target: np.ndarray, spacing: tuple[float, ...]) -> float | None:
    if not prediction.any() or not target.any():
        return None
    from scipy.ndimage import binary_erosion, distance_transform_edt

    pred_surface = prediction ^ binary_erosion(prediction)
    target_surface = target ^ binary_erosion(target)
    distance_to_target = distance_transform_edt(~target_surface, sampling=spacing)
    distance_to_prediction = distance_transform_edt(~pred_surface, sampling=spacing)
    distances = np.concatenate((distance_to_target[pred_surface], distance_to_prediction[target_surface]))
    return float(np.percentile(distances, 95))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained 2D U-Net on held-out patient test cases.")
    parser.add_argument("--summary", type=Path, default=PROJECT_ROOT / "data" / "processed" / "dataset_summary.json")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "backend" / "models" / "best_model.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "backend" / "models" / "evaluation.json")
    args = parser.parse_args()
    if not args.summary.is_file() or not args.checkpoint.is_file():
        parser.error("Dataset summary and trained checkpoint are required before evaluation.")

    import torch
    import torch.nn.functional as functional

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    pairs = load_pairs(summary, args.dataset_root, "test")
    if not pairs:
        parser.error("No validated held-out test patients are available. Download and prepare the dataset first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        parser.error("Checkpoint format is invalid; expected a NeuroVision training checkpoint.")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    pair_results: list[dict[str, Any]] = []
    with torch.no_grad():
        for pair in pairs:
            volume = pair["image"]
            mask = pair["mask"].astype(bool)
            predicted_volume = np.zeros(mask.shape, dtype=bool)
            for index in range(volume.shape[2]):
                original_slice = volume[:, :, index]
                image_slice = resize_slice(original_slice).to(device)
                logits = model(image_slice)
                predicted = (logits.argmax(dim=1)[0].cpu().numpy() == 1).astype(np.uint8)
                predicted_volume[:, :, index] = restore_mask(predicted, original_slice.shape).astype(bool)
            intersection = int(np.logical_and(predicted_volume, mask).sum())
            predicted_count, target_count = int(predicted_volume.sum()), int(mask.sum())
            denominator = predicted_count + target_count
            union = predicted_count + target_count - intersection
            pair_results.append({
                "subject_key": pair["subject_key"],
                "dice": (2 * intersection / denominator) if denominator else 1.0,
                "iou": (intersection / union) if union else 1.0,
                "hd95_mm": _hd95(predicted_volume, mask, pair["spacing"]),
            })

    grouped_results: dict[str, list[dict[str, Any]]] = {}
    for result in pair_results:
        grouped_results.setdefault(result["subject_key"], []).append(result)
    patient_results = []
    for subject_key, results in grouped_results.items():
        distances = [result["hd95_mm"] for result in results if result["hd95_mm"] is not None]
        patient_results.append({
            "subject_key": subject_key,
            "dice": float(np.mean([result["dice"] for result in results])),
            "iou": float(np.mean([result["iou"] for result in results])),
            "hd95_mm": float(np.mean(distances)) if distances else None,
        })

    hd95_values = [result["hd95_mm"] for result in patient_results if result["hd95_mm"] is not None]
    metrics = {
        "dice": float(np.mean([result["dice"] for result in patient_results])),
        "iou": float(np.mean([result["iou"] for result in patient_results])),
        "hd95_mm": float(np.mean(hd95_values)) if hd95_values else None,
    }
    report = {
        "available": True,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": "held_out_test_patients",
        "evaluated_subjects": len(patient_results),
        "model_version": args.checkpoint.name,
        "metrics": metrics,
        "per_subject": patient_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"evaluated_subjects": len(patient_results), "metrics": metrics, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
