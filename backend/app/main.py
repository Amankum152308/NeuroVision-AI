from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .services.database import (
    get_inference,
    get_scan,
    get_scan_file_path,
    initialize_database,
    list_scans,
    save_inference,
    save_scan,
    set_scan_status,
)
from .services.imaging import inspect_file
from .services.scan_deletion import (
    ScanDeletionConflict,
    ScanDeletionError,
    delete_scan_files_and_record,
)
from .services.workflows import (
    current_job,
    dataset_status,
    start_dataset_preparation,
    start_training,
)


class TrainingRequest(BaseModel):
    epochs: int = Field(default=50, ge=1, le=500)
    batch_size: int = Field(default=1, ge=1, le=2)
    learning_rate: float = Field(default=0.001, gt=0, le=0.1)
    patch_size: tuple[int, int, int] = (128, 128, 32)
    device: Literal["auto", "cpu", "cuda"] = "auto"


class BulkDeleteRequest(BaseModel):
    scan_ids: list[str] = Field(min_length=1, max_length=100)


ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
UPLOAD_DIR = BACKEND_DIR / "uploads"
PREDICTION_DIR = BACKEND_DIR / "predictions"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
_scan_lifecycle_lock = threading.Lock()
_active_inferences: set[str] = set()


def _configured_path(name: str, default: Path) -> Path:
    configured = os.environ.get(name)
    if not configured:
        return default
    path = Path(configured)
    return path if path.is_absolute() else ROOT / path


DATABASE_PATH = _configured_path("NEUROVISION_DATABASE", BACKEND_DIR / "neurovision.sqlite3")
MAX_BYTES = 512 * 1024 * 1024
ALLOWED_SUFFIXES = {".dcm", ".nii", ".zip"}

app = FastAPI(
    title="NeuroVision AI API",
    description="Educational research prototype for MRI review. Not a clinical diagnostic system.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://neurovision-ai-ruddy.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.on_event("startup")
def startup() -> None:
    initialize_database(DATABASE_PATH)


@app.get("/")
def root() -> dict[str, str]:
    return {"name": "NeuroVision AI API", "docs": "/docs"}


@app.get("/api/health")
def health() -> dict[str, Any]:
    initialize_database(DATABASE_PATH)
    from .ml.training import checkpoint_status

    return {
        "status": "ok",
        "service": "neurovision-api",
        "model_ready": checkpoint_status(model_checkpoint())["model_ready"],
        "disclaimer": "Educational research prototype; not for clinical diagnosis.",
    }


@app.get("/api/scans")
def scans() -> dict[str, list[dict[str, Any]]]:
    initialize_database(DATABASE_PATH)
    return {"items": list_scans(DATABASE_PATH)}


@app.delete("/api/scans/bulk")
def delete_scans_bulk(request: BulkDeleteRequest) -> dict[str, Any]:
    scan_ids = [_validated_scan_id(scan_id) for scan_id in request.scan_ids]
    if len(scan_ids) != len(set(scan_ids)):
        raise HTTPException(status_code=422, detail="Duplicate scan IDs are not allowed.")

    deleted = []
    failed = []
    for scan_id in scan_ids:
        try:
            deleted.append(_delete_scan(scan_id))
        except ScanDeletionError as exc:
            failed.append({"scan_id": scan_id, "status_code": exc.status_code, "detail": str(exc)})
        except sqlite3.Error as exc:
            failed.append({
                "scan_id": scan_id,
                "status_code": 500,
                "detail": "The scan record could not be removed because of a database error.",
            })
        except OSError as exc:
            failed.append({
                "scan_id": scan_id,
                "status_code": 500,
                "detail": "Scan files could not be safely moved or removed; the scan record was preserved.",
            })
    return {
        "deleted": deleted,
        "failed": failed,
        "deleted_count": len(deleted),
        "failed_count": len(failed),
    }


@app.delete("/api/scans/{scan_id}")
def delete_scan(scan_id: str) -> dict[str, Any]:
    scan_id = _validated_scan_id(scan_id)
    try:
        return _delete_scan(scan_id)
    except ScanDeletionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="The scan record could not be removed because of a database error.",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail="Scan files could not be safely moved or removed; the scan record was preserved.",
        ) from exc


@app.get("/api/dataset/status")
def dataset_readiness() -> dict[str, Any]:
    return dataset_status(ROOT / "data" / "processed" / "training_dataset")


@app.post("/api/dataset/prepare", status_code=202)
def prepare_training_dataset() -> dict[str, Any]:
    try:
        return start_dataset_preparation(
            ROOT / "data" / "raw",
            ROOT / "data" / "processed" / "training_dataset",
            ROOT / "data" / "processed" / "dataset_summary.json",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/training/status")
def training_status() -> dict[str, Any]:
    from .ml.training import checkpoint_status

    return {
        "job": current_job(),
        "model": checkpoint_status(model_checkpoint()),
    }


@app.post("/api/training/start", status_code=202)
def start_model_training(request: TrainingRequest) -> dict[str, Any]:
    if any(size < 8 or size > 256 or size % 8 for size in request.patch_size):
        raise HTTPException(
            status_code=422,
            detail="Each patch dimension must be between 8 and 256 voxels and divisible by 8.",
        )
    readiness = dataset_status(ROOT / "data" / "processed" / "training_dataset")
    if not readiness["ready_for_training"]:
        raise HTTPException(
            status_code=409,
            detail="Prepare at least three geometry-validated patient groups with train, validation, and test splits before training.",
        )
    try:
        return start_training(
            ROOT / "data" / "processed" / "training_dataset",
            model_checkpoint().parent,
            epochs=request.epochs,
            batch_size=request.batch_size,
            learning_rate=request.learning_rate,
            patch_size=request.patch_size,
            device_preference=request.device,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/upload", status_code=201)
async def upload_scan(file: UploadFile = File(...)) -> dict[str, Any]:
    scan_id = str(uuid.uuid4())
    suffix = _safe_suffix(file.filename or "")
    if suffix not in ALLOWED_SUFFIXES and not (file.filename or "").lower().endswith(".nii.gz"):
        await file.close()
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a DICOM (.dcm), NIfTI (.nii/.nii.gz), or ZIP archive.",
        )
    if (file.filename or "").lower().endswith(".nii.gz"):
        suffix = ".nii.gz"

    destination = UPLOAD_DIR / f"{scan_id}{suffix}"
    total = 0
    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_BYTES:
                    raise HTTPException(status_code=413, detail="File exceeds the 512 MB upload limit.")
                output.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        try:
            metadata = inspect_file(destination)
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc

        record = {
            "id": scan_id,
            "filename": f"scan_{scan_id[:8]}{suffix}",
            "size_bytes": total,
            "status": "uploaded",
            "model_status": "not_trained",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata,
        }
        save_scan(DATABASE_PATH, record, str(destination))
        return record
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise
    except (OSError, sqlite3.Error) as exc:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="The upload could not be stored. Check local storage access.") from exc
    finally:
        await file.close()


@app.get("/api/analyze/{scan_id}")
@app.post("/api/analyze/{scan_id}")
def analyze(scan_id: str) -> dict[str, Any]:
    with _scan_lifecycle_lock:
        scan = get_scan(DATABASE_PATH, scan_id)
        if scan is None:
            raise HTTPException(status_code=404, detail="Scan not found.")
        if scan_id in _active_inferences:
            raise HTTPException(status_code=409, detail="Inference is already running for this scan.")
        _active_inferences.add(scan_id)
    try:
        if not model_checkpoint().is_file():
            return {
                "scan_id": scan_id,
                "status": "model_not_trained",
                "model_status": "not_trained",
                "message": "Model not trained yet — please prepare dataset and train the model.",
                "metrics": None,
                "prediction": None,
            }
        if not scan["filename"].lower().endswith((".nii", ".nii.gz")):
            return {
                "scan_id": scan_id,
                "status": "inference_not_supported_for_format",
                "model_status": "checkpoint_available",
                "message": "Current inference supports 3D NIfTI scans only. No segmentation was generated.",
                "metrics": None,
                "prediction": None,
            }
        set_scan_status(DATABASE_PATH, scan_id, "processing", "inference_running")
        from .ml.inference import run_nifti_inference

        source = Path(get_scan_file_path(DATABASE_PATH, scan_id) or "")
        output = PREDICTION_DIR / f"{scan_id}_{uuid.uuid4().hex[:8]}_mask.nii.gz"
        inference = run_nifti_inference(source, model_checkpoint(), output)
        save_inference(
            DATABASE_PATH,
            scan_id,
            inference,
            datetime.now(timezone.utc).isoformat(),
        )
    except ImportError as exc:
        _mark_inference_failed(scan_id)
        raise HTTPException(status_code=503, detail="Inference requires the optional PyTorch dependency.") from exc
    except ValueError as exc:
        _mark_inference_failed(scan_id)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        _mark_inference_failed(scan_id)
        raise HTTPException(status_code=503, detail="The model could not run in this environment.") from exc
    except (OSError, sqlite3.Error) as exc:
        _mark_inference_failed(scan_id)
        raise HTTPException(status_code=500, detail="Inference could not complete or be stored.") from exc
    finally:
        with _scan_lifecycle_lock:
            _active_inferences.discard(scan_id)
    return {
        "scan_id": scan_id,
        "status": "segmented",
        "model_status": "inference_completed",
        "message": "Model inference completed. Review the prediction before any research use.",
        "metrics": None,
        "prediction": {
            key: value for key, value in inference.items()
            if key not in {"mask_path"}
        },
    }


@app.get("/api/scans/{scan_id}/slice")
def scan_slice(
    scan_id: str,
    axis: str = Query(default="axial", pattern="^(axial|coronal|sagittal)$"),
    index: int | None = Query(default=None, ge=0),
) -> Response:
    import numpy as np
    from io import BytesIO
    from PIL import Image

    scan = get_scan(DATABASE_PATH, scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan not found.")
    source_path = Path(get_scan_file_path(DATABASE_PATH, scan_id) or "")
    slice_orientation = axis
    if source_path.name.lower().endswith((".nii", ".nii.gz")):
        try:
            import nibabel as nib

            volume = np.asarray(nib.as_closest_canonical(nib.load(str(source_path))).dataobj, dtype=np.float32)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="NIfTI image could not be opened for viewing.") from exc
        axis_number = {"sagittal": 0, "coronal": 1, "axial": 2}[axis]
        slice_count = int(volume.shape[axis_number])
        selected_index = slice_count // 2 if index is None else index
        if selected_index >= slice_count:
            raise HTTPException(status_code=422, detail="Slice index is outside the volume dimensions.")
        image_slice = np.take(volume, selected_index, axis=axis_number)
        inference = get_inference(DATABASE_PATH, scan_id)
        mask_slice = None
        if inference and Path(inference["mask_path"]).is_file():
            mask_image = nib.as_closest_canonical(nib.load(inference["mask_path"]))
            if mask_image.shape != nib.as_closest_canonical(nib.load(str(source_path))).shape:
                raise HTTPException(status_code=422, detail="Segmentation geometry does not match the scan.")
            mask_slice = np.take(np.asarray(mask_image.dataobj), selected_index, axis=axis_number) > 0
    elif source_path.suffix.lower() == ".dcm":
        if axis != "axial" or index not in (None, 0):
            raise HTTPException(status_code=422, detail="A single DICOM image only provides one axial image.")
        try:
            import pydicom

            pixel_data = pydicom.dcmread(str(source_path)).pixel_array
            if pixel_data.ndim != 2:
                raise ValueError("Only single-channel DICOM images can be previewed.")
            image_slice = pixel_data.astype(np.float32)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="DICOM pixel data could not be decoded.") from exc
        selected_index, slice_count, mask_slice = 0, 1, None
        slice_orientation = "acquisition-plane"
    else:
        raise HTTPException(status_code=415, detail="ZIP previews are unavailable until the archive series is prepared.")

    finite = np.isfinite(image_slice)
    if not finite.any():
        raise HTTPException(status_code=422, detail="The selected image slice has no finite voxel values.")
    low, high = np.percentile(image_slice[finite], [1, 99])
    grayscale = np.zeros(image_slice.shape, dtype=np.uint8)
    if high > low:
        grayscale[finite] = np.clip((image_slice[finite] - low) / (high - low) * 255, 0, 255).astype(np.uint8)
    rgb = np.repeat(grayscale[:, :, None], 3, axis=2)
    if mask_slice is not None:
        rgb[mask_slice] = (rgb[mask_slice] * 0.35 + np.array([255, 64, 64]) * 0.65).astype(np.uint8)
    output = BytesIO()
    Image.fromarray(rgb).save(output, format="PNG")
    return Response(
        content=output.getvalue(),
        media_type="image/png",
        headers={
            "X-Slice-Index": str(selected_index),
            "X-Slice-Count": str(slice_count),
            "X-Orientation": slice_orientation,
        },
    )


@app.get("/api/scans/{scan_id}/segmentation")
def segmentation_file(scan_id: str) -> FileResponse:
    if get_scan(DATABASE_PATH, scan_id) is None:
        raise HTTPException(status_code=404, detail="Scan not found.")
    inference = get_inference(DATABASE_PATH, scan_id)
    if inference is None or not Path(inference["mask_path"]).is_file():
        raise HTTPException(status_code=404, detail="No completed segmentation is available for this scan.")
    return FileResponse(inference["mask_path"], media_type="application/gzip", filename=inference["mask_filename"])


@app.get("/api/scans/{scan_id}/surface")
def segmentation_surface(scan_id: str) -> dict[str, Any]:
    if get_scan(DATABASE_PATH, scan_id) is None:
        raise HTTPException(status_code=404, detail="Scan not found.")
    inference = get_inference(DATABASE_PATH, scan_id)
    if inference is None or not Path(inference["mask_path"]).is_file():
        raise HTTPException(status_code=404, detail="No completed segmentation is available for this scan.")
    try:
        from .services.surface import build_surface_mesh

        mesh = build_surface_mesh(Path(inference["mask_path"]))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        **mesh,
        "model_version": inference["model_version"],
        "source": "saved_model_inference_mask",
    }


@app.get("/api/models/status")
def models_status() -> dict[str, Any]:
    checkpoint = model_checkpoint()
    from .ml.training import checkpoint_status

    status = checkpoint_status(checkpoint)
    return {
        **status,
        "checkpoint_present": checkpoint.is_file(),
    }


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    evaluation_path = BACKEND_DIR / "models" / "evaluation.json"
    if not evaluation_path.is_file():
        return {"available": False, "metrics": None, "message": "No model evaluation results are available."}
    try:
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Stored evaluation results could not be read.") from exc
    if not isinstance(evaluation, dict) or not isinstance(evaluation.get("metrics"), dict):
        return {"available": False, "metrics": None, "message": "No model evaluation results are available."}
    measured = evaluation["metrics"]
    dice = measured.get("dice")
    iou = measured.get("iou")
    hd95 = measured.get("hd95_mm")
    subjects = evaluation.get("evaluated_subjects")
    if (
        evaluation.get("available") is not True
        or evaluation.get("evaluation_split") != "held_out_test_patients"
        or not isinstance(evaluation.get("evaluated_at"), str)
        or not isinstance(evaluation.get("model_version"), str)
        or isinstance(subjects, bool)
        or not isinstance(subjects, int)
        or subjects < 1
        or not _is_metric(dice, 0.0, 1.0)
        or not _is_metric(iou, 0.0, 1.0)
        or (hd95 is not None and not _is_metric(hd95, 0.0, None))
    ):
        raise HTTPException(status_code=500, detail="Stored evaluation results failed schema validation.")
    return {"available": True, **evaluation}


@app.get("/api/reports/{scan_id}")
def report(scan_id: str) -> Response:
    scan = get_scan(DATABASE_PATH, scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan not found.")
    try:
        from .services.reports import create_scan_report

        pdf = create_scan_report(
            scan,
            model_checkpoint().is_file(),
            get_inference(DATABASE_PATH, scan_id),
            metrics(),
        )
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="PDF report support is unavailable; install backend requirements.") from exc
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="neurovision-report-{scan_id[:8]}.pdf"'},
    )


def model_checkpoint() -> Path:
    return _configured_path("NEUROVISION_MODEL_CHECKPOINT", BACKEND_DIR / "models" / "best_model.pt")


def _delete_scan(scan_id: str) -> dict[str, Any]:
    with _scan_lifecycle_lock:
        if scan_id in _active_inferences:
            raise ScanDeletionConflict("This scan is currently undergoing inference and cannot be deleted.")
        return delete_scan_files_and_record(
            DATABASE_PATH,
            UPLOAD_DIR,
            PREDICTION_DIR,
            scan_id,
            protected_paths=(
                model_checkpoint(),
                BACKEND_DIR / "models" / "best_model.pt",
                BACKEND_DIR / "models" / "latest_model.pt",
                BACKEND_DIR / "models" / "training_history.json",
                BACKEND_DIR / "models" / "training_history.csv",
                BACKEND_DIR / "models" / "evaluation.json",
            ),
        )


def _validated_scan_id(scan_id: str) -> str:
    try:
        return str(uuid.UUID(scan_id))
    except (ValueError, AttributeError) as exc:
        raise HTTPException(status_code=422, detail="A valid scan ID is required.") from exc


def _mark_inference_failed(scan_id: str) -> None:
    try:
        set_scan_status(DATABASE_PATH, scan_id, "failed", "inference_failed")
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail="Inference failed and its scan status could not be updated.",
        ) from exc


def _safe_suffix(filename: str) -> str:
    basename = Path(filename.replace("\\", "/")).name
    match = re.search(r"(\.nii\.gz|\.nii|\.dcm|\.zip)$", basename, flags=re.IGNORECASE)
    return match.group(1).lower() if match else Path(basename).suffix.lower()


def _is_metric(value: Any, minimum: float, maximum: float | None) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < minimum:
        return False
    try:
        finite = math.isfinite(float(value))
    except OverflowError:
        return False
    return finite and (maximum is None or value <= maximum)
