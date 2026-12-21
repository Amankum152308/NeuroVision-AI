from __future__ import annotations

import hashlib
import math
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Callable


ProgressCallback = Callable[[dict[str, Any]], None]
_HEADER_TAGS = [
    "Modality",
    "SOPClassUID",
    "SOPInstanceUID",
    "SeriesInstanceUID",
    "StudyInstanceUID",
    "PatientID",
    "Rows",
    "Columns",
    "PixelSpacing",
    "ImageOrientationPatient",
    "ImagePositionPatient",
]


def convert_rtstruct_pairs(
    source_root: Path,
    output_root: Path,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    import nibabel as nib
    import numpy as np
    import pydicom

    source_root = source_root.resolve()
    if not source_root.is_dir():
        raise ValueError("The configured DICOM dataset directory does not exist.")

    paths = sorted(path for path in source_root.rglob("*") if path.is_file() and path.suffix.lower() == ".dcm")
    if not paths:
        raise ValueError("No DICOM files were found in the configured dataset directory.")

    images_by_sop: dict[str, dict[str, Any]] = {}
    duplicate_sops: set[str] = set()
    rtstruct_paths: list[Path] = []
    unreadable_headers = 0
    for index, path in enumerate(paths, start=1):
        try:
            header = pydicom.dcmread(
                str(path),
                stop_before_pixels=True,
                specific_tags=_HEADER_TAGS,
                force=False,
            )
        except Exception:
            unreadable_headers += 1
            continue

        modality = str(getattr(header, "Modality", "") or "").strip().upper()
        if modality == "RTSTRUCT":
            rtstruct_paths.append(path)
            continue
        if modality != "MR":
            continue
        sop_uid = str(getattr(header, "SOPInstanceUID", "") or "")
        required = (
            sop_uid,
            str(getattr(header, "SeriesInstanceUID", "") or ""),
            str(getattr(header, "StudyInstanceUID", "") or ""),
            getattr(header, "Rows", None),
            getattr(header, "Columns", None),
            getattr(header, "PixelSpacing", None),
            getattr(header, "ImageOrientationPatient", None),
            getattr(header, "ImagePositionPatient", None),
        )
        if not all(required):
            continue

        info = {
            "path": path,
            "sop_uid": sop_uid,
            "series_uid": str(header.SeriesInstanceUID),
            "study_uid": str(header.StudyInstanceUID),
            "patient_id": str(getattr(header, "PatientID", "") or ""),
            "rows": int(header.Rows),
            "columns": int(header.Columns),
            "pixel_spacing": tuple(float(value) for value in header.PixelSpacing),
            "orientation": tuple(float(value) for value in header.ImageOrientationPatient),
            "position": tuple(float(value) for value in header.ImagePositionPatient),
        }
        if sop_uid in images_by_sop:
            duplicate_sops.add(sop_uid)
        else:
            images_by_sop[sop_uid] = info

        if progress and index % 1000 == 0:
            progress({
                "stage": "indexing_dicom",
                "current": index,
                "total": len(paths),
                "message": "Indexing DICOM headers without reading pixel data.",
            })

    for sop_uid in duplicate_sops:
        images_by_sop.pop(sop_uid, None)

    if not rtstruct_paths:
        raise ValueError("No DICOM RT Structure Set files were found.")

    output_root.mkdir(parents=True, exist_ok=True)
    converted = 0
    reused = 0
    reasons: Counter[str] = Counter()
    for index, rtstruct_path in enumerate(rtstruct_paths, start=1):
        if progress:
            progress({
                "stage": "converting_rtstruct",
                "current": index,
                "total": len(rtstruct_paths),
                "message": "Validating MRI references and rasterizing labeled RTSTRUCT contours.",
            })
        try:
            result = _convert_one_rtstruct(
                rtstruct_path,
                images_by_sop,
                output_root,
                nib,
                np,
                pydicom,
            )
            if result == "reused":
                reused += 1
            else:
                converted += 1
        except ValueError as exc:
            reason = str(exc)
            reasons[reason] += 1
        except Exception as exc:
            reasons[f"conversion failed ({type(exc).__name__})"] += 1

    if converted + reused == 0:
        raise ValueError(
            "No supported TV RTSTRUCT/MRI pairs could be prepared. "
            f"{sum(reasons.values())} annotation files were rejected."
        )

    return {
        "status": "prepared" if not reasons else "prepared_with_warnings",
        "converted_pairs": converted,
        "reused_pairs": reused,
        "rejected_rtstructs": sum(reasons.values()),
        "rejection_reasons": dict(sorted(reasons.items())),
        "unreadable_dicom_headers": unreadable_headers,
        "ambiguous_duplicate_mri_sops": len(duplicate_sops),
        "annotation_source": "DICOM RTSTRUCT ROI named TV",
        "clinical_ground_truth_confirmed": False,
    }


def _convert_one_rtstruct(
    rtstruct_path: Path,
    images_by_sop: dict[str, dict[str, Any]],
    output_root: Path,
    nib: Any,
    np: Any,
    pydicom: Any,
) -> str:
    dataset = pydicom.dcmread(str(rtstruct_path), force=False)
    roi_names = {
        int(item.ROINumber): str(item.ROIName).strip().casefold()
        for item in getattr(dataset, "StructureSetROISequence", [])
        if hasattr(item, "ROINumber") and hasattr(item, "ROIName")
    }
    rois = [
        item for item in getattr(dataset, "ROIContourSequence", [])
        if roi_names.get(int(getattr(item, "ReferencedROINumber", -1))) == "tv"
    ]
    if len(rois) != 1:
        raise ValueError("expected exactly one ROI named TV")

    contours = list(getattr(rois[0], "ContourSequence", []))
    if not contours:
        raise ValueError("TV ROI has no contours")

    referenced_sops: set[str] = set()
    for contour in contours:
        if str(getattr(contour, "ContourGeometricType", "")) != "CLOSED_PLANAR":
            raise ValueError("TV ROI contains unsupported contour geometry")
        references = list(getattr(contour, "ContourImageSequence", []))
        if len(references) != 1:
            raise ValueError("each TV contour must reference exactly one MRI slice")
        referenced_sops.add(str(references[0].ReferencedSOPInstanceUID))

    referenced_images = [images_by_sop.get(sop_uid) for sop_uid in referenced_sops]
    if not referenced_images or any(image is None for image in referenced_images):
        raise ValueError("TV contour references are missing or ambiguous")
    series_uids = {image["series_uid"] for image in referenced_images}
    study_uids = {image["study_uid"] for image in referenced_images}
    patient_ids = {image["patient_id"] for image in referenced_images}
    if len(series_uids) != 1 or len(study_uids) != 1 or len(patient_ids) != 1:
        raise ValueError("TV contours reference multiple MRI series or subjects")

    series_uid = next(iter(series_uids))
    study_uid = next(iter(study_uids))
    patient_id = next(iter(patient_ids))
    if (
        str(getattr(dataset, "StudyInstanceUID", "") or "") != study_uid
        or (
            patient_id
            and str(getattr(dataset, "PatientID", "") or "") != patient_id
        )
    ):
        raise ValueError("RTSTRUCT and referenced MRI subject/study do not match")

    series_images = [
        image for image in images_by_sop.values()
        if image["series_uid"] == series_uid
        and image["study_uid"] == study_uid
        and image["patient_id"] == patient_id
    ]
    if len(series_images) < 2:
        raise ValueError("referenced MRI series is not a 3D volume")
    reference = series_images[0]
    orientation = np.asarray(reference["orientation"], dtype=np.float64)
    pixel_spacing = np.asarray(reference["pixel_spacing"], dtype=np.float64)
    row_direction, column_direction = orientation[:3], orientation[3:]
    if (
        orientation.shape != (6,)
        or not np.isfinite(orientation).all()
        or pixel_spacing.shape != (2,)
        or not np.isfinite(pixel_spacing).all()
        or np.any(pixel_spacing <= 0)
        or not math.isclose(float(np.linalg.norm(row_direction)), 1.0, abs_tol=1e-3)
        or not math.isclose(float(np.linalg.norm(column_direction)), 1.0, abs_tol=1e-3)
        or not math.isclose(float(np.dot(row_direction, column_direction)), 0.0, abs_tol=1e-3)
    ):
        raise ValueError("referenced MRI series has invalid orientation or pixel spacing")
    normal = np.cross(row_direction, column_direction)
    normal /= np.linalg.norm(normal)

    for image in series_images:
        if (
            image["rows"] != reference["rows"]
            or image["columns"] != reference["columns"]
            or not np.allclose(image["orientation"], orientation, rtol=0.0, atol=1e-4)
            or not np.allclose(image["pixel_spacing"], pixel_spacing, rtol=0.0, atol=1e-4)
            or not np.isfinite(image["position"]).all()
        ):
            raise ValueError("referenced MRI series has inconsistent slice geometry")

    series_images.sort(key=lambda image: float(np.dot(image["position"], normal)))
    positions = np.asarray([image["position"] for image in series_images], dtype=np.float64)
    deltas = np.diff(positions, axis=0)
    projections = deltas @ normal
    if (
        not np.isfinite(deltas).all()
        or np.any(projections <= 1e-5)
        or not np.allclose(projections, np.median(projections), rtol=0.0, atol=1e-3)
        or not np.allclose(deltas, np.median(deltas, axis=0), rtol=0.0, atol=1e-3)
        or np.any(np.abs(deltas @ row_direction) > 0.1)
        or np.any(np.abs(deltas @ column_direction) > 0.1)
    ):
        raise ValueError("referenced MRI series has duplicate, missing, nonuniform, or sheared slices")

    index_by_sop = {image["sop_uid"]: index for index, image in enumerate(series_images)}
    if not referenced_sops.issubset(index_by_sop):
        raise ValueError("TV contours do not map to the selected MRI series")

    case_key = patient_id or rtstruct_path.parent.name
    subject_hash = hashlib.sha256(f"patient:{case_key}".encode("utf-8")).hexdigest()[:16]
    series_hash = hashlib.sha256(series_uid.encode("utf-8")).hexdigest()[:12]
    pair_dir = output_root / subject_hash
    image_path = pair_dir / f"series_{series_hash}_image.nii.gz"
    mask_path = pair_dir / f"series_{series_hash}_mask.nii.gz"
    if image_path.exists() or mask_path.exists():
        if image_path.is_file() and mask_path.is_file():
            return "reused"
        raise ValueError("an incomplete output pair already exists; existing files were preserved")

    volume = np.empty(
        (reference["columns"], reference["rows"], len(series_images)),
        dtype=np.float32,
    )
    for index, image_info in enumerate(series_images):
        image_ds = pydicom.dcmread(str(image_info["path"]), force=False)
        pixels = np.asarray(image_ds.pixel_array)
        if pixels.ndim != 2 or pixels.shape != (reference["rows"], reference["columns"]):
            raise ValueError("referenced MRI series contains unsupported pixel dimensions")
        slope = float(getattr(image_ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(image_ds, "RescaleIntercept", 0.0) or 0.0)
        if not math.isfinite(slope) or not math.isfinite(intercept):
            raise ValueError("referenced MRI series has invalid rescale parameters")
        volume[:, :, index] = (pixels.astype(np.float32) * slope + intercept).T

    mask = np.zeros(volume.shape, dtype=np.uint8)
    image_by_sop = {image["sop_uid"]: image for image in series_images}
    for contour in contours:
        references = list(contour.ContourImageSequence)
        sop_uid = str(references[0].ReferencedSOPInstanceUID)
        image_info = image_by_sop[sop_uid]
        points = np.asarray(contour.ContourData, dtype=np.float64)
        if points.size < 9 or points.size % 3 or not np.isfinite(points).all():
            raise ValueError("TV contour contains invalid polygon coordinates")
        points = points.reshape(-1, 3)
        if len(np.unique(points, axis=0)) < 3:
            raise ValueError("TV contour has fewer than three unique vertices")
        delta = points - np.asarray(image_info["position"], dtype=np.float64)
        plane_error = np.abs(delta @ normal)
        if float(plane_error.max()) > 0.1:
            raise ValueError("TV contour is not coplanar with its referenced MRI slice")
        columns = (delta @ row_direction) / pixel_spacing[1]
        rows = (delta @ column_direction) / pixel_spacing[0]
        slice_mask = _rasterize_polygon(rows, columns, reference["rows"], reference["columns"], np)
        mask[:, :, index_by_sop[sop_uid]] |= slice_mask.T.astype(np.uint8)

    if not np.any(mask):
        raise ValueError("TV contours produced an empty label volume")

    lps_to_ras = np.diag([-1.0, -1.0, 1.0])
    affine = np.eye(4, dtype=np.float64)
    affine[:3, 0] = lps_to_ras @ row_direction * pixel_spacing[1]
    affine[:3, 1] = lps_to_ras @ column_direction * pixel_spacing[0]
    affine[:3, 2] = lps_to_ras @ normal * float(np.median(projections))
    affine[:3, 3] = lps_to_ras @ positions[0]

    image_header = nib.Nifti1Header()
    image_header.set_data_dtype(np.float32)
    image_header.set_xyzt_units("mm")
    image = nib.Nifti1Image(volume, affine, image_header)
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    mask_header = image_header.copy()
    mask_header.set_data_dtype(np.uint8)
    label = nib.Nifti1Image(mask, affine, mask_header)
    label.set_qform(affine, code=1)
    label.set_sform(affine, code=1)

    pair_dir.mkdir(parents=True, exist_ok=True)
    temporary_suffix = f".{uuid.uuid4().hex}.tmp.nii.gz"
    image_temp = pair_dir / f"{image_path.name}{temporary_suffix}"
    mask_temp = pair_dir / f"{mask_path.name}{temporary_suffix}"
    installed_image = False
    try:
        nib.save(image, str(image_temp))
        nib.save(label, str(mask_temp))
        image_temp.replace(image_path)
        installed_image = True
        mask_temp.replace(mask_path)
    except Exception:
        if installed_image and not mask_path.exists():
            image_path.unlink(missing_ok=True)
        raise
    finally:
        image_temp.unlink(missing_ok=True)
        mask_temp.unlink(missing_ok=True)
    return "converted"


def _rasterize_polygon(rows: Any, columns: Any, height: int, width: int, np: Any):
    rows = np.asarray(rows, dtype=np.float64)
    columns = np.asarray(columns, dtype=np.float64)
    row_min = max(0, int(np.floor(rows.min())))
    row_max = min(height - 1, int(np.ceil(rows.max())))
    column_min = max(0, int(np.floor(columns.min())))
    column_max = min(width - 1, int(np.ceil(columns.max())))
    result = np.zeros((height, width), dtype=bool)
    if row_min > row_max or column_min > column_max:
        raise ValueError("TV contour lies outside its referenced MRI image")

    yy, xx = np.mgrid[row_min:row_max + 1, column_min:column_max + 1]
    inside = np.zeros(yy.shape, dtype=bool)
    boundary = np.zeros(yy.shape, dtype=bool)
    for index in range(len(rows)):
        next_index = (index + 1) % len(rows)
        row1, row2 = rows[index], rows[next_index]
        column1, column2 = columns[index], columns[next_index]
        delta_row = row2 - row1
        delta_column = column2 - column1
        cross = (xx - column1) * delta_row - (yy - row1) * delta_column
        dot = (xx - column1) * delta_column + (yy - row1) * delta_row
        length_squared = delta_column * delta_column + delta_row * delta_row
        if length_squared > 1e-16:
            boundary |= (
                (np.abs(cross) <= 1e-7)
                & (dot >= -1e-7)
                & (dot <= length_squared + 1e-7)
            )
        if abs(delta_row) > 1e-12:
            crosses_ray = (row1 > yy) != (row2 > yy)
            intersection_column = column1 + (yy - row1) * delta_column / delta_row
            inside ^= crosses_ray & (xx < intersection_column)
    result[row_min:row_max + 1, column_min:column_max + 1] = inside | boundary
    return result
