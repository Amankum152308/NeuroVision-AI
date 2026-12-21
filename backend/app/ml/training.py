from __future__ import annotations

import csv
import json
import os
import pickle
import random
import threading
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..services.dataset import inspect_dataset
from .data import load_nifti_pair
from .model import build_unet


ProgressCallback = Callable[[dict[str, Any]], None]
PATCH_SIZE = (128, 128, 32)
ARCHITECTURE = "neurovision-3d-unet-v1"
_CHECKPOINT_CACHE_LOCK = threading.Lock()
_CHECKPOINT_STATUS_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}


def train_model(
    dataset_root: Path,
    output_dir: Path,
    *,
    epochs: int = 50,
    batch_size: int = 1,
    learning_rate: float = 1e-3,
    patch_size: tuple[int, int, int] = PATCH_SIZE,
    base_channels: int = 8,
    device_preference: str = "auto",
    seed: int = 42,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset, Sampler
    except ImportError as exc:
        raise RuntimeError("Training requires PyTorch; install backend/requirements-ml.txt.") from exc

    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or len(patch_size) != 3:
        raise ValueError("Training epochs, batch size, learning rate, and patch dimensions must be positive.")
    if any(size < 8 or size % 8 for size in patch_size):
        raise ValueError("Each 3D patch dimension must be at least 8 and divisible by 8.")
    if base_channels < 2:
        raise ValueError("The base channel count must be at least 2.")
    if device_preference not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be 'auto', 'cpu', or 'cuda'.")

    summary = inspect_dataset(dataset_root, seed=seed)
    if summary["status"] != "scanned":
        raise ValueError("No prepared imaging data was found.")
    valid_pairs = [pair for pair in summary["paired_nifti"] if pair.get("geometry_matches")]
    pair_records = [
        {
            "image": pair["image"],
            "mask": pair["mask"],
            "subject_key": pair["subject_key"],
            "split": pair["split"],
        }
        for pair in valid_pairs
        if pair.get("split") in {"train", "validation", "test"}
    ]
    subject_splits = {
        split: {record["subject_key"] for record in pair_records if record["split"] == split}
        for split in ("train", "validation", "test")
    }
    if any(not subject_splits[split] for split in ("train", "validation", "test")):
        raise ValueError(
            "Training requires at least one patient group in each train, validation, and held-out test split."
        )

    train_records = [record for record in pair_records if record["split"] == "train"]
    validation_records = [record for record in pair_records if record["split"] == "validation"]
    for record in pair_records:
        load_nifti_pair(dataset_root, record["image"], record["mask"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    cuda_available = torch.cuda.is_available()
    if device_preference == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but is not available in this PyTorch environment.")
    device_name = "cuda" if device_preference == "cuda" or (device_preference == "auto" and cuda_available) else "cpu"
    device = torch.device(device_name)

    class PatchDataset(Dataset):
        def __init__(self, records: list[dict[str, Any]], samples_per_volume: int, training: bool) -> None:
            self.records = records
            self.samples_per_volume = samples_per_volume
            self.training = training
            self.cached_index = -1
            self.cached_data: tuple[np.ndarray, np.ndarray] | None = None

        def __len__(self) -> int:
            return len(self.records) * self.samples_per_volume

        def __getitem__(self, index: int):
            record_index = index // self.samples_per_volume
            if record_index != self.cached_index:
                record = self.records[record_index]
                image, mask, _ = load_nifti_pair(dataset_root, record["image"], record["mask"])
                self.cached_data = image, mask
                self.cached_index = record_index
            if self.cached_data is None:
                raise RuntimeError("Validated dataset pair could not be loaded.")

            image, mask = self.cached_data
            generator = random if self.training else random.Random(seed + index)
            positive_voxels = np.argwhere(mask > 0)
            if positive_voxels.size and (not self.training or generator.random() < 0.75):
                center = positive_voxels[generator.randrange(len(positive_voxels))]
            else:
                center = np.asarray([
                    generator.randrange(size) for size in mask.shape
                ])
            starts = [
                max(0, min(size - patch, int(position) - patch // 2))
                for size, patch, position in zip(mask.shape, patch_size, center)
            ]
            ends = [
                min(size, start + patch)
                for size, start, patch in zip(mask.shape, starts, patch_size)
            ]
            image_patch = image[
                starts[0]:ends[0],
                starts[1]:ends[1],
                starts[2]:ends[2],
            ]
            mask_patch = mask[
                starts[0]:ends[0],
                starts[1]:ends[1],
                starts[2]:ends[2],
            ]
            padding = [
                (0, patch - extent)
                for patch, extent in zip(patch_size, image_patch.shape)
            ]
            image_patch = np.pad(image_patch, padding, mode="constant")
            mask_patch = np.pad(mask_patch, padding, mode="constant")
            return (
                torch.from_numpy(np.ascontiguousarray(image_patch[None], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(mask_patch, dtype=np.int64)),
            )

    class VolumeGroupedSampler(Sampler[int]):
        def __len__(self) -> int:
            return len(train_dataset)

        def __iter__(self):
            volume_indices = list(range(len(train_records)))
            random.shuffle(volume_indices)
            for volume_index in volume_indices:
                first_sample = volume_index * train_dataset.samples_per_volume
                yield from range(first_sample, first_sample + train_dataset.samples_per_volume)

    train_dataset = PatchDataset(train_records, samples_per_volume=4, training=True)
    validation_dataset = PatchDataset(validation_records, samples_per_volume=1, training=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=VolumeGroupedSampler(),
        num_workers=0,
    )
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False, num_workers=0)
    model = build_unet(base_channels=base_channels, num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best_model.pt"
    best_candidate_path = output_dir / ".best_model.pending.pt"
    latest_path = output_dir / "latest_model.pt"
    history_path = output_dir / "training_history.json"
    history: list[dict[str, float | int]] = []
    best_dice = -1.0
    has_positive_labels = any(
        np.any(load_nifti_pair(dataset_root, record["image"], record["mask"])[1])
        for record in train_records
    )
    if not has_positive_labels:
        raise ValueError("The training split contains no positive segmentation labels.")

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = _segmentation_loss(logits, masks, torch)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        validation_losses = []
        intersection = predicted_voxels = target_voxels = 0
        with torch.no_grad():
            for images, masks in validation_loader:
                logits = model(images.to(device))
                target = masks.to(device)
                validation_losses.append(float(_segmentation_loss(logits, target, torch).cpu()))
                predicted = logits.argmax(dim=1) == 1
                expected = target == 1
                intersection += int((predicted & expected).sum().cpu())
                predicted_voxels += int(predicted.sum().cpu())
                target_voxels += int(expected.sum().cpu())

        denominator = predicted_voxels + target_voxels
        validation_dice = 2 * intersection / denominator if denominator else 1.0
        union = predicted_voxels + target_voxels - intersection
        validation_iou = intersection / union if union else 1.0
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "validation_patch_loss": float(np.mean(validation_losses)),
            "validation_patch_dice": validation_dice,
            "validation_patch_iou": validation_iou,
        }
        history.append(row)
        _atomic_json(history_path, history)

        checkpoint = {
            "format_version": 1,
            "architecture": ARCHITECTURE,
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "validation_patch_dice": validation_dice,
            "validation_patch_iou": validation_iou,
            "config": {
                "base_channels": base_channels,
                "num_classes": 2,
                "patch_size": list(patch_size),
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "epochs_requested": epochs,
                "seed": seed,
                "device": device_name,
                "normalization": "1st-99th percentile per volume, clipped to [0, 1]",
            },
        }
        _atomic_checkpoint(latest_path, checkpoint, torch)
        if validation_dice > best_dice:
            best_dice = validation_dice
            _atomic_checkpoint(best_candidate_path, checkpoint, torch)

        _write_csv(output_dir / "training_history.csv", history)
        if progress:
            progress({
                "stage": "training",
                "epoch": epoch,
                "epochs": epochs,
                **row,
                "device": str(device),
            })

    if not best_candidate_path.is_file():
        raise RuntimeError("Training completed without producing a validated best checkpoint.")
    best_candidate_path.replace(best_path)
    return {
        "status": "completed",
        "epochs_completed": epochs,
        "best_validation_patch_dice": best_dice,
        "best_checkpoint": best_path.name,
        "latest_checkpoint": latest_path.name,
        "history_file": history_path.name,
        "device": str(device),
        "train_patient_groups": len(subject_splits["train"]),
        "validation_patient_groups": len(subject_splits["validation"]),
        "held_out_test_patient_groups": len(subject_splits["test"]),
        "held_out_test_metrics_computed": False,
    }


def load_compatible_checkpoint(path: Path, device: Any = "cpu"):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Inference requires PyTorch; install backend/requirements-ml.txt.") from exc
    if not path.is_file():
        raise ValueError("No trained model checkpoint is available.")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError("The model checkpoint is unreadable or incompatible.") from exc
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("format_version") != 1
        or checkpoint.get("architecture") != ARCHITECTURE
        or not isinstance(checkpoint.get("state_dict"), dict)
        or not isinstance(checkpoint.get("config"), dict)
    ):
        raise ValueError("The checkpoint is not a trained NeuroVision 3D U-Net model.")
    config = checkpoint["config"]
    try:
        base_channels = int(config["base_channels"])
        model = build_unet(base_channels=base_channels, num_classes=2).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("The checkpoint model weights do not match the supported 3D U-Net.") from exc
    return model, checkpoint


def checkpoint_status(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "model_ready": False,
            "status": "not_trained",
            "message": "No trained model checkpoint is available.",
        }
    try:
        stat = path.stat()
    except OSError as exc:
        return {
            "model_ready": False,
            "status": "checkpoint_invalid",
            "message": f"The checkpoint could not be inspected: {exc}",
        }
    signature = (stat.st_mtime_ns, stat.st_size)
    cache_key = str(path.resolve())
    with _CHECKPOINT_CACHE_LOCK:
        cached = _CHECKPOINT_STATUS_CACHE.get(cache_key)
        if cached and cached[:2] == signature:
            return dict(cached[2])
    try:
        _, checkpoint = load_compatible_checkpoint(path, device="cpu")
    except (RuntimeError, ValueError) as exc:
        result = {
            "model_ready": False,
            "status": "checkpoint_invalid",
            "message": str(exc),
        }
    else:
        result = {
            "model_ready": True,
            "status": "checkpoint_available",
            "message": None,
            "checkpoint_name": path.name,
            "trained_epochs": int(checkpoint.get("epoch", 0)),
            "validation_patch_dice": float(checkpoint.get("validation_patch_dice", 0.0)),
        }
    with _CHECKPOINT_CACHE_LOCK:
        _CHECKPOINT_STATUS_CACHE[cache_key] = (*signature, dict(result))
    return result


def _segmentation_loss(logits: Any, target: Any, torch: Any):
    cross_entropy = torch.nn.functional.cross_entropy(logits, target)
    probabilities = torch.softmax(logits, dim=1)[:, 1]
    target_positive = (target == 1).to(probabilities.dtype)
    intersection = (probabilities * target_positive).sum()
    denominator = probabilities.sum() + target_positive.sum()
    dice_loss = 1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return cross_entropy + dice_loss


def _atomic_checkpoint(path: Path, checkpoint: dict[str, Any], torch: Any) -> None:
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Any) -> None:
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_csv(path: Path, history: list[dict[str, float | int]]) -> None:
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
