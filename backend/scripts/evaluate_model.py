from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ml.data import load_nifti_pair
from app.ml.inference import _predict_volume
from app.ml.training import load_compatible_checkpoint
from app.services.dataset import inspect_dataset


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
    parser = argparse.ArgumentParser(description="Evaluate the trained 3D U-Net on held-out patient test cases.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "training_dataset",
    )
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "backend" / "models" / "best_model.pt")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "backend" / "models" / "evaluation.json")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("A trained checkpoint is required before evaluation.")

    import torch

    summary = inspect_dataset(args.dataset_root)
    records = [
        pair for pair in summary["paired_nifti"]
        if pair.get("geometry_matches") and pair.get("split") == "test"
    ]
    if not records:
        parser.error("No validated held-out test patients are available. Prepare labeled data first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_compatible_checkpoint(args.checkpoint, device=device)
    model.eval()
    patch_size = tuple(int(value) for value in checkpoint["config"]["patch_size"])

    pair_results: list[dict[str, Any]] = []
    for pair in records:
        volume, mask, spacing = load_nifti_pair(args.dataset_root, pair["image"], pair["mask"])
        prediction = _predict_volume(model, volume, patch_size, device, torch).astype(bool)
        expected = mask.astype(bool)
        intersection = int(np.logical_and(prediction, expected).sum())
        predicted_count, target_count = int(prediction.sum()), int(expected.sum())
        denominator = predicted_count + target_count
        union = predicted_count + target_count - intersection
        pair_results.append({
            "subject_key": pair["subject_key"],
            "dice": (2 * intersection / denominator) if denominator else 1.0,
            "iou": (intersection / union) if union else 1.0,
            "hd95_mm": _hd95(prediction, expected, spacing),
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
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()[:12]
    report = {
        "available": True,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": "held_out_test_patients",
        "evaluated_subjects": len(patient_results),
        "model_version": digest,
        "metrics": metrics,
        "per_subject": patient_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"evaluated_subjects": len(patient_results), "metrics": metrics, "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
