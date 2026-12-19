from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from .services.database import (
    get_inference,
    get_scan,
    get_scan_file_path,
    initialize_database,
    list_scans,
    save_inference,
    save_scan,
)
from .services.imaging import inspect_file

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
UPLOAD_DIR = BACKEND_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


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
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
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
    return {
        "status": "ok",
        "service": "neurovision-api",
        "model_ready": model_checkpoint().is_file(),
        "disclaimer": "Educational research prototype; not for clinical diagnosis.",
    }


@app.get("/api/scans")
def scans() -> dict[str, list[dict[str, Any]]]:
    initialize_database(DATABASE_PATH)
    return {"items": list_scans(DATABASE_PATH)}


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
    scan = get_scan(DATABASE_PATH, scan_id)
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan not found.")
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
    try:
        from .ml.inference import run_nifti_inference

        source = Path(get_scan_file_path(DATABASE_PATH, scan_id) or "")
        output = BACKEND_DIR / "predictions" / f"{scan_id}_mask.nii.gz"
        inference = run_nifti_inference(source, model_checkpoint(), output)
        save_inference(
            DATABASE_PATH,
            scan_id,
            inference,
            datetime.now(timezone.utc).isoformat(),
        )
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Inference requires the optional PyTorch and MONAI dependencies.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="The model could not run in this environment.") from exc
    except (OSError, sqlite3.Error) as exc:
        raise HTTPException(status_code=500, detail="Inference could not complete or be stored.") from exc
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
    ready = checkpoint.is_file()
    return {
        "model_ready": ready,
        "checkpoint_present": ready,
        "checkpoint_name": checkpoint.name if ready else None,
        "status": "checkpoint_available" if ready else "not_trained",
        "message": None if ready else "Model not trained yet — please prepare dataset and train the model.",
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
