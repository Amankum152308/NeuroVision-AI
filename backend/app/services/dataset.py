from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


MASK_TOKENS = {"mask", "masks", "seg", "segmentation", "label", "labels", "annotation", "annotations"}


def _nifti_stem(path: Path) -> str:
    name = path.name.lower()
    return name[:-7] if name.endswith(".nii.gz") else path.stem.lower()


def _mask_key(path: Path) -> str:
    tokens = re.split(r"[_\-. ]+", _nifti_stem(path))
    while tokens and tokens[-1] in MASK_TOKENS:
        tokens.pop()
    return "_".join(tokens)


def _subject_key(root: Path, path: Path, patient_id: str | None = None) -> str:
    parent_parts = path.relative_to(root).parent.parts
    identity = patient_id or (parent_parts[0] if parent_parts else "__root_level_group__")
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def patient_splits(subject_keys: list[str], seed: int = 42) -> dict[str, str]:
    unique = sorted(set(subject_keys))
    if len(unique) < 3:
        return {key: "train" for key in unique}
    ranked = sorted(unique, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())
    validation_count = max(1, round(len(ranked) * 0.15))
    test_count = max(1, round(len(ranked) * 0.15))
    if validation_count + test_count >= len(ranked):
        validation_count = test_count = 1
    assignments = {key: "train" for key in ranked}
    for key in ranked[:validation_count]:
        assignments[key] = "validation"
    for key in ranked[validation_count:validation_count + test_count]:
        assignments[key] = "test"
    return assignments


def inspect_dataset(root: Path, seed: int = 42) -> dict[str, Any]:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")

    nifti_paths = sorted(path for path in root.rglob("*") if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")))
    image_paths = [path for path in nifti_paths if not _is_mask(path)]
    mask_paths = [path for path in nifti_paths if _is_mask(path)]

    image_records: dict[tuple[str, str], dict[str, Any]] = {}
    for image_path in image_paths:
        key = (str(image_path.parent.relative_to(root)).lower(), _nifti_stem(image_path))
        record: dict[str, Any] = {
            "path": str(image_path.relative_to(root)),
            "subject_key": _subject_key(root, image_path),
            "format": "NIfTI",
            "geometry_valid": False,
        }
        try:
            import nibabel as nib
            from .imaging import nifti_spacing_mm

            image = nib.load(str(image_path))
            shape = tuple(int(value) for value in image.shape)
            spacing = nifti_spacing_mm(image)
            import numpy as np

            orientation = nib.aff2axcodes(image.affine)
            affine = np.asarray(image.affine, dtype=float)
            if (
                len(shape) != 3
                or spacing is None
                or not np.isfinite(affine).all()
                or abs(float(np.linalg.det(affine[:3, :3]))) <= 1e-8
                or any(code is None for code in orientation)
            ):
                raise ValueError("Expected a 3D image with valid orientation and known physical units.")
            record.update({
                "dimensions": list(shape),
                "voxel_spacing_mm": list(spacing),
                "orientation_codes": list(orientation),
                "geometry_valid": True,
            })
        except Exception as exc:
            record["geometry_error"] = str(exc)[:160]
        image_records[key] = record

    paired: list[dict[str, Any]] = []
    unmatched_masks: list[str] = []
    matched_image_keys: set[tuple[str, str]] = set()
    for mask_path in mask_paths:
        parent = str(mask_path.parent.relative_to(root)).lower()
        mask_key = _mask_key(mask_path)
        candidates = [
            key for key in image_records
            if key[0] == parent and (key[1] == mask_key or key[1].startswith(mask_key + "_"))
        ]
        if len(candidates) != 1:
            unmatched_masks.append(str(mask_path.relative_to(root)))
            continue
        image_key = candidates[0]
        image = image_records[image_key]
        try:
            import nibabel as nib
            from .imaging import nifti_spacing_mm

            mask_image = nib.load(str(mask_path))
            mask_shape = tuple(int(value) for value in mask_image.shape)
            mask_spacing = nifti_spacing_mm(mask_image)
            import numpy as np

            geometry_matches = (
                image.get("geometry_valid", False)
                and mask_shape == tuple(image.get("dimensions", []))
                and mask_spacing is not None
                and np.allclose(mask_spacing, image.get("voxel_spacing_mm", []), rtol=0.01, atol=1e-4)
                and np.allclose(mask_image.affine, nib.load(str(root / image["path"])).affine, rtol=0.01, atol=1e-4)
            )
        except Exception:
            geometry_matches = False
        paired.append({
            "image": image["path"],
            "mask": str(mask_path.relative_to(root)),
            "subject_key": image["subject_key"],
            "geometry_matches": bool(geometry_matches),
        })
        matched_image_keys.add(image_key)

    dicom_series: dict[str, dict[str, Any]] = {}
    dicom_seg_count = 0
    dicom_files = [path for path in root.rglob("*.dcm") if path.is_file()]
    if dicom_files:
        try:
            import pydicom
        except ImportError as exc:
            raise RuntimeError("DICOM inventory requires pydicom; install backend requirements.") from exc
        for path in dicom_files:
            try:
                dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=False)
            except Exception:
                continue
            modality = str(getattr(dataset, "Modality", ""))
            if modality == "SEG":
                dicom_seg_count += 1
                continue
            series_id = str(getattr(dataset, "SeriesInstanceUID", ""))
            if not series_id:
                continue
            try:
                orientation = tuple(float(value) for value in getattr(dataset, "ImageOrientationPatient", ()))
                pixel_spacing = tuple(float(value) for value in getattr(dataset, "PixelSpacing", ()))
                position = tuple(float(value) for value in getattr(dataset, "ImagePositionPatient", ()))
                shape = (int(getattr(dataset, "Rows", 0) or 0), int(getattr(dataset, "Columns", 0) or 0))
            except (TypeError, ValueError):
                orientation, pixel_spacing, position, shape = (), (), (), (0, 0)
            geometry_valid = (
                len(orientation) == 6
                and len(pixel_spacing) == 2
                and len(position) == 3
                and all(math.isfinite(value) for value in (*orientation, *pixel_spacing, *position))
                and all(value > 0 for value in pixel_spacing)
                and all(shape)
            )
            if geometry_valid:
                row_direction, column_direction = orientation[:3], orientation[3:]
                geometry_valid = (
                    math.isclose(sum(value * value for value in row_direction), 1.0, abs_tol=1e-3)
                    and math.isclose(sum(value * value for value in column_direction), 1.0, abs_tol=1e-3)
                    and math.isclose(sum(a * b for a, b in zip(row_direction, column_direction)), 0.0, abs_tol=1e-3)
                )
            series = dicom_series.get(series_id)
            if series is None:
                dicom_series[series_id] = {
                    "format": "DICOM",
                    "slice_count": 1,
                    "subject_key": _subject_key(root, path, str(getattr(dataset, "PatientID", "")) or None),
                    "modality": modality or "Unknown",
                    "geometry_valid": geometry_valid,
                    "_orientation": orientation,
                    "_pixel_spacing": pixel_spacing,
                    "_shape": shape,
                    "_positions": [position],
                }
                continue
            series["slice_count"] += 1
            series["_positions"].append(position)
            series["geometry_valid"] = bool(
                series["geometry_valid"]
                and geometry_valid
                and shape == series["_shape"]
                and all(math.isclose(left, right, abs_tol=1e-4) for left, right in zip(orientation, series["_orientation"]))
                and all(math.isclose(left, right, abs_tol=1e-4) for left, right in zip(pixel_spacing, series["_pixel_spacing"]))
            )

    for series in dicom_series.values():
        positions = series.pop("_positions")
        orientation = series.pop("_orientation")
        spacing = series.pop("_pixel_spacing")
        shape = series.pop("_shape")
        if len(positions) > 1 and len(orientation) == 6:
            normal = (
                orientation[1] * orientation[5] - orientation[2] * orientation[4],
                orientation[2] * orientation[3] - orientation[0] * orientation[5],
                orientation[0] * orientation[4] - orientation[1] * orientation[3],
            )
            projected_positions = sorted(
                sum(position[axis] * normal[axis] for axis in range(3))
                for position in positions
                if len(position) == 3
            )
            distances = [
                projected_positions[index + 1] - projected_positions[index]
                for index in range(len(projected_positions) - 1)
            ]
            series["geometry_valid"] = bool(
                series["geometry_valid"]
                and distances
                and all(math.isfinite(value) for value in distances)
                and all(abs(value) > 0 for value in distances)
                and all(abs(abs(value) - abs(distances[0])) < 1e-3 for value in distances)
            )
            if series["geometry_valid"]:
                series["voxel_spacing_mm"] = [spacing[1], spacing[0], abs(distances[0])]
        elif len(positions) < 2:
            series["geometry_valid"] = False
        series["geometry_status"] = "validated_series_geometry" if series["geometry_valid"] else (
            "single_slice_only" if series["slice_count"] < 2 else "incomplete_or_inconsistent"
        )
        series["dimensions"] = [series["slice_count"], *shape] if shape else []
        if spacing:
            series["in_plane_spacing_mm"] = list(spacing)

    all_subject_keys = [record["subject_key"] for record in image_records.values()]
    all_subject_keys.extend(series["subject_key"] for series in dicom_series.values())
    splits = patient_splits(all_subject_keys, seed)
    for image in image_records.values():
        image["split"] = splits.get(image["subject_key"], "unassigned")
    for pair in paired:
        pair["split"] = splits.get(pair["subject_key"], "unassigned")
    for series in dicom_series.values():
        series["split"] = splits.get(series["subject_key"], "unassigned")

    has_data = bool(nifti_paths or dicom_files)
    return {
        "status": "scanned" if has_data else "dataset_not_downloaded",
        "root": str(root),
        "summary": {
            "nifti_images": len(image_paths),
            "nifti_masks": len(mask_paths),
            "geometry_valid_images": sum(bool(item["geometry_valid"]) for item in image_records.values()),
            "paired_nifti": len(paired),
            "geometry_valid_pairs": sum(item["geometry_matches"] for item in paired),
            "unmatched_masks": len(unmatched_masks),
            "unmatched_images": len(image_records) - len(matched_image_keys),
            "dicom_series": len(dicom_series),
            "dicom_seg_objects": dicom_seg_count,
            "patient_groups": len(splits),
        },
        "images": list(image_records.values()),
        "paired_nifti": paired,
        "unmatched_masks": unmatched_masks,
        "dicom_series": list(dicom_series.values()),
        "patient_splits": splits,
        "limitations": [
            "DICOM SEG objects are inventoried but not converted or paired automatically.",
            "Only unambiguous same-folder NIfTI name matches are paired.",
            "Geometry and orientation must be reviewed before training; matching shape alone is insufficient.",
            "NIfTI patient grouping uses the first directory below the selected root; root-level files are conservatively grouped together. Verify this matches patient boundaries.",
            "When NIfTI and DICOM representations of the same subject are mixed, verify their folder-derived and DICOM-derived subject groups before using splits.",
            "Subject group identifiers are one-way hashes and are not patient identifiers.",
        ],
        "next_steps": [] if has_data else [
            "Install the official NBIA Data Retriever from TCIA.",
            "Open data/manifest/Vestibular-Schwannoma-SEG-Feb-2021-manifest.tcia in NBIA Data Retriever.",
            "Download a small subset and select data/raw (or a subfolder under it) as the destination.",
            "Run: py -3.11 backend/scripts/prepare_dataset.py --input data/raw",
        ],
    }


def save_dataset_summary(root: Path, output: Path, seed: int = 42) -> dict[str, Any]:
    summary = inspect_dataset(root, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _is_mask(path: Path) -> bool:
    tokens = set(re.split(r"[_\-. ]+", _nifti_stem(path)))
    return bool(tokens & MASK_TOKENS)
