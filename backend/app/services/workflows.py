from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from ..ml.training import train_model
from .dataset import inspect_dataset, save_dataset_summary
from .rtstruct import convert_rtstruct_pairs


_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="neurovision-workflow")
_lock = threading.Lock()
_job: dict[str, Any] = {
    "job_id": None,
    "type": None,
    "status": "idle",
    "stage": None,
    "progress": 0.0,
    "error": None,
    "result": None,
}


def dataset_status(dataset_root: Path) -> dict[str, Any]:
    job = current_job()
    if job["type"] == "dataset_preparation" and job["status"] in {"queued", "running"}:
        return {
            "status": "preparing",
            "ready_for_training": False,
            "paired_volumes": 0,
            "patient_groups": 0,
            "train_patient_groups": 0,
            "validation_patient_groups": 0,
            "test_patient_groups": 0,
            "message": "Dataset preparation is still validating local RTSTRUCT annotations.",
        }
    if not dataset_root.is_dir():
        return {
            "status": "not_prepared",
            "ready_for_training": False,
            "paired_volumes": 0,
            "patient_groups": 0,
            "train_patient_groups": 0,
            "validation_patient_groups": 0,
            "test_patient_groups": 0,
            "message": "Prepare the local DICOM dataset or provide paired MRI and binary-label NIfTI files.",
        }

    summary = inspect_dataset(dataset_root)
    pairs = [pair for pair in summary["paired_nifti"] if pair.get("geometry_matches")]
    split_groups = {
        split: {
            pair["subject_key"]
            for pair in pairs
            if pair.get("split") == split
        }
        for split in ("train", "validation", "test")
    }
    ready = all(split_groups[split] for split in split_groups)
    return {
        "status": "ready" if ready else "needs_more_labeled_subjects",
        "ready_for_training": ready,
        "paired_volumes": len(pairs),
        "patient_groups": len({pair["subject_key"] for pair in pairs}),
        "train_patient_groups": len(split_groups["train"]),
        "validation_patient_groups": len(split_groups["validation"]),
        "test_patient_groups": len(split_groups["test"]),
        "unmatched_images": summary["summary"]["unmatched_images"],
        "unmatched_masks": summary["summary"]["unmatched_masks"],
        "invalid_geometry_pairs": len(summary["paired_nifti"]) - len(pairs),
        "message": (
            "Geometry-validated labeled volumes are split by patient group."
            if ready
            else "At least one patient group is required in each train, validation, and test split."
        ),
    }


def current_job() -> dict[str, Any]:
    with _lock:
        return dict(_job)


def start_dataset_preparation(
    source_root: Path,
    dataset_root: Path,
    summary_path: Path,
) -> dict[str, Any]:
    def operation(progress: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        conversion = convert_rtstruct_pairs(source_root, dataset_root, progress)
        summary = save_dataset_summary(dataset_root, summary_path)
        result = {
            **conversion,
            "paired_volumes": summary["summary"]["geometry_valid_pairs"],
            "patient_groups": summary["summary"]["patient_groups"],
            "ready_for_training": dataset_status(dataset_root)["ready_for_training"],
        }
        return result

    return _start_job("dataset_preparation", operation)


def start_training(
    dataset_root: Path,
    output_dir: Path,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patch_size: tuple[int, int, int],
    device_preference: str,
) -> dict[str, Any]:
    def operation(progress: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        return train_model(
            dataset_root,
            output_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patch_size=patch_size,
            device_preference=device_preference,
            progress=progress,
        )

    return _start_job("training", operation)


def _start_job(
    job_type: str,
    operation: Callable[[Callable[[dict[str, Any]], None]], dict[str, Any]],
) -> dict[str, Any]:
    with _lock:
        if _job["status"] in {"queued", "running"}:
            raise RuntimeError("Another dataset or training job is already running.")
        job_id = str(uuid.uuid4())
        _job.update({
            "job_id": job_id,
            "type": job_type,
            "status": "queued",
            "stage": "queued",
            "progress": 0.0,
            "error": None,
            "result": None,
        })
    _executor.submit(_execute_job, job_id, operation)
    return current_job()


def _execute_job(
    job_id: str,
    operation: Callable[[Callable[[dict[str, Any]], None]], dict[str, Any]],
) -> None:
    def progress(update: dict[str, Any]) -> None:
        with _lock:
            if _job["job_id"] == job_id:
                _job.update(update)
                _job["status"] = "running"
                if update.get("stage") == "indexing_dicom" and update.get("total"):
                    _job["progress"] = 0.5 * update["current"] / update["total"]
                elif update.get("stage") == "converting_rtstruct" and update.get("total"):
                    _job["progress"] = 0.5 + 0.5 * update["current"] / update["total"]
                elif update.get("stage") == "training" and update.get("epochs"):
                    _job["progress"] = update["epoch"] / update["epochs"]

    with _lock:
        if _job["job_id"] == job_id:
            _job["status"] = "running"

    try:
        result = operation(progress)
    except Exception as exc:
        with _lock:
            if _job["job_id"] == job_id:
                _job.update({
                    "status": "failed",
                    "stage": "failed",
                    "error": str(exc),
                })
        return

    with _lock:
        if _job["job_id"] == job_id:
            _job.update({
                "status": "completed",
                "stage": "completed",
                "progress": 1.0,
                "error": None,
                "result": result,
            })
