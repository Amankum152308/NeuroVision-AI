from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import zipfile
import math


def inspect_file(path: Path) -> dict[str, Any]:
    name = path.name.lower()
    if name.endswith((".nii", ".nii.gz")):
        return _inspect_nifti(path)
    if path.suffix.lower() == ".dcm":
        return _inspect_dicom(path)
    if path.suffix.lower() == ".zip":
        return _inspect_zip(path)
    raise ValueError("Unsupported file type. Upload DICOM, NIfTI (.nii/.nii.gz), or ZIP.")


def _inspect_nifti(path: Path) -> dict[str, Any]:
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ValueError("NIfTI support is unavailable; install the backend requirements.") from exc
    try:
        image = nib.load(str(path))
        shape = tuple(int(value) for value in image.shape)
        spacing_raw = tuple(float(value) for value in image.header.get_zooms()[:3])
        orientation = tuple(nib.aff2axcodes(image.affine))
        canonical = nib.as_closest_canonical(image)
        canonical_shape = tuple(int(value) for value in canonical.shape)
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable NIfTI image.") from exc
    if len(shape) != 3 or len(spacing_raw) != 3 or any(not math.isfinite(value) or value <= 0 for value in spacing_raw):
        raise ValueError("NIfTI image must be 3D and have finite positive voxel spacing.")
    affine = image.affine
    if not _is_valid_affine(affine) or any(code is None for code in orientation):
        raise ValueError("NIfTI image has invalid or ambiguous orientation geometry.")
    spacing = nifti_spacing_mm(image)
    canonical_spacing = nifti_spacing_mm(canonical)
    return {
        "format": "NIfTI",
        "dimensions": list(shape),
        "voxel_spacing_mm": [round(value, 5) for value in spacing] if spacing else None,
        "spatial_unit": image.header.get_xyzt_units()[0],
        "voxel_spacing_status": "available_in_mm" if spacing else "unknown_spatial_unit",
        "orientation_codes": list(orientation),
        "canonical_dimensions": list(canonical_shape),
        "canonical_voxel_spacing_mm": [round(value, 5) for value in canonical_spacing] if canonical_spacing else None,
        "canonical_orientation_codes": list(nib.aff2axcodes(canonical.affine)),
        "geometry_status": "header_geometry_available" if spacing else "orientation_available_spacing_units_unknown",
    }


def _inspect_dicom(path: Path) -> dict[str, Any]:
    import numpy as np

    try:
        import pydicom
        dataset = pydicom.dcmread(str(path), stop_before_pixels=True, force=False)
    except ImportError as exc:
        raise ValueError("DICOM support is unavailable; install the backend requirements.") from exc
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable DICOM image.") from exc
    rows = int(getattr(dataset, "Rows", 0) or 0)
    columns = int(getattr(dataset, "Columns", 0) or 0)
    if rows < 1 or columns < 1:
        raise ValueError("DICOM file does not contain valid image dimensions.")
    metadata: dict[str, Any] = {
        "format": "DICOM",
        "modality": str(getattr(dataset, "Modality", "Unknown")),
        "dimensions": [rows, columns],
        "geometry_status": "single_slice_geometry",
    }
    spacing = getattr(dataset, "PixelSpacing", None)
    if spacing and len(spacing) == 2:
        try:
            spacing_values = [float(value) for value in spacing]
        except (TypeError, ValueError) as exc:
            raise ValueError("DICOM image has invalid in-plane spacing.") from exc
        if any(not math.isfinite(value) or value <= 0 for value in spacing_values):
            raise ValueError("DICOM image has invalid in-plane spacing.")
        metadata["in_plane_spacing_mm"] = [round(value, 5) for value in spacing_values]
    orientation = getattr(dataset, "ImageOrientationPatient", None)
    if orientation and len(orientation) == 6:
        try:
            axes = [float(value) for value in orientation]
        except (TypeError, ValueError) as exc:
            raise ValueError("DICOM image has invalid orientation vectors.") from exc
        row_direction, column_direction = axes[:3], axes[3:]
        vectors_valid = (
            all(math.isfinite(value) for value in axes)
            and math.isclose(sum(value * value for value in row_direction), 1.0, abs_tol=1e-3)
            and math.isclose(sum(value * value for value in column_direction), 1.0, abs_tol=1e-3)
            and math.isclose(sum(a * b for a, b in zip(row_direction, column_direction)), 0.0, abs_tol=1e-3)
        )
        if not vectors_valid:
            metadata["acquisition_plane"] = "unknown"
            metadata["geometry_status"] = "orientation_invalid"
            return metadata
        metadata["orientation_patient_axes"] = [round(value, 5) for value in axes]
        normal = np.cross(row_direction, column_direction)
        dominant_axis = max(range(3), key=lambda index: abs(normal[index]))
        metadata["acquisition_plane"] = (
            ("sagittal", "coronal", "axial")[dominant_axis]
            if abs(normal[dominant_axis]) >= 0.9
            else "oblique"
        )
        metadata["geometry_status"] = "orientation_available_single_slice"
    else:
        metadata["acquisition_plane"] = "unknown"
    return metadata


def _inspect_zip(path: Path) -> dict[str, Any]:
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [item for item in archive.infolist() if not item.is_dir()]
            if len(entries) > 20000:
                raise ValueError("ZIP archive contains too many files.")
            if any(item.flag_bits & 0x1 for item in entries):
                raise ValueError("Encrypted ZIP archives are not supported.")
            if any(Path(item.filename.replace("\\", "/")).is_absolute() or ".." in Path(item.filename.replace("\\", "/")).parts for item in entries):
                raise ValueError("ZIP archive contains unsafe file paths.")
            image_entries = [
                item for item in entries
                if item.filename.lower().endswith((".dcm", ".nii", ".nii.gz"))
            ]
            if not image_entries:
                raise ValueError("ZIP archive contains no DICOM or NIfTI image files.")
    except zipfile.BadZipFile as exc:
        raise ValueError("The uploaded ZIP archive is invalid.") from exc
    return {
        "format": "ZIP archive",
        "archive_entries": len(entries),
        "image_entries": len(image_entries),
        "archive_contents_status": "image_files_listed_not_extracted",
    }


def normalize_volume(volume: Any) -> Any:
    import numpy as np

    values = np.asarray(volume, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("Image volume has no finite voxel values.")
    low, high = np.percentile(values[finite], [1, 99])
    if high <= low:
        raise ValueError("Image volume has no usable intensity range.")
    normalized = np.zeros(values.shape, dtype=np.float32)
    normalized[finite] = np.clip((values[finite] - low) / (high - low), 0.0, 1.0)
    return normalized


def load_nifti_volume(path: Path) -> tuple[Any, dict[str, Any]]:
    import nibabel as nib
    import numpy as np

    image = nib.as_closest_canonical(nib.load(str(path)))
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError("Only 3D NIfTI volumes are supported for image processing.")
    if not np.isfinite(data).all():
        raise ValueError("NIfTI image contains non-finite voxel values.")
    if not _is_valid_affine(image.affine):
        raise ValueError("NIfTI image has invalid orientation geometry.")
    spacing = nifti_spacing_mm(image)
    if spacing is None:
        raise ValueError("NIfTI spatial units are unknown; verify them before volume processing.")
    geometry = {
        "dimensions": list(data.shape),
        "voxel_spacing_mm": list(spacing),
        "spatial_unit": image.header.get_xyzt_units()[0],
        "orientation_codes": list(nib.aff2axcodes(image.affine)),
        "affine": image.affine.tolist(),
    }
    return data, geometry


def load_dicom_series(paths: Sequence[Path]) -> tuple[Any, dict[str, Any]]:
    import numpy as np
    import pydicom

    slices = []
    reference_orientation = None
    normal = None
    for path in paths:
        try:
            item = pydicom.dcmread(str(path), force=False)
            pixels = item.pixel_array
            orientation = np.asarray(item.ImageOrientationPatient, dtype=float)
            position = np.asarray(item.ImagePositionPatient, dtype=float)
            pixel_spacing = np.asarray(item.PixelSpacing, dtype=float)
        except Exception as exc:
            raise ValueError("DICOM series is missing readable pixel data or spatial geometry.") from exc
        if (
            pixels.ndim != 2
            or orientation.shape != (6,)
            or position.shape != (3,)
            or pixel_spacing.shape != (2,)
            or not np.isfinite(orientation).all()
            or not np.isfinite(position).all()
            or not np.isfinite(pixel_spacing).all()
            or np.any(pixel_spacing <= 0)
        ):
            raise ValueError("DICOM series contains incompatible image geometry.")
        row_direction, column_direction = orientation[:3], orientation[3:]
        if (
            not np.isclose(np.linalg.norm(row_direction), 1.0, atol=1e-3)
            or not np.isclose(np.linalg.norm(column_direction), 1.0, atol=1e-3)
            or not np.isclose(np.dot(row_direction, column_direction), 0.0, atol=1e-3)
        ):
            raise ValueError("DICOM image orientation vectors are invalid.")
        if reference_orientation is None:
            reference_orientation = orientation
            normal = np.cross(orientation[:3], orientation[3:])
        elif not np.allclose(reference_orientation, orientation, atol=1e-4):
            raise ValueError("DICOM series has inconsistent image orientations.")
        slices.append((float(np.dot(position, normal)), pixels, item, position))
    if not slices:
        raise ValueError("No DICOM slices were provided.")
    slices.sort(key=lambda value: value[0])
    reference = slices[0][2]
    if any(item[1].shape != slices[0][1].shape for item in slices):
        raise ValueError("DICOM series has inconsistent slice dimensions.")
    pixel_spacing = [float(value) for value in getattr(reference, "PixelSpacing", ())]
    spacing = [pixel_spacing[1], pixel_spacing[0]]
    if len(slices) > 1:
        distances = np.diff([item[0] for item in slices])
        slice_spacing = abs(float(distances[0]))
        if slice_spacing <= 0 or np.any(np.abs(distances) < 1e-6) or not np.allclose(np.abs(distances), slice_spacing, atol=1e-3):
            raise ValueError("DICOM series has duplicate or invalid slice positions.")
        spacing.append(slice_spacing)
    else:
        slice_spacing = float(getattr(reference, "SpacingBetweenSlices", getattr(reference, "SliceThickness", 0)) or 0)
        spacing.append(slice_spacing)
    if len(spacing) != 3 or any(value <= 0 for value in spacing):
        raise ValueError("DICOM series has incomplete or invalid voxel spacing.")
    volume = np.stack([item[1] for item in slices], axis=2).transpose(1, 0, 2).astype(np.float32)
    geometry = {
        "dimensions": list(volume.shape),
        "voxel_spacing_mm": spacing,
        "orientation_patient_axes": reference_orientation.tolist(),
        "geometry_status": "validated_series_geometry",
    }
    return volume, geometry


def extract_slice(volume: Any, axis: int, index: int) -> Any:
    if axis not in (0, 1, 2):
        raise ValueError("Slice axis must be 0 (axial), 1 (coronal), or 2 (sagittal).")
    if volume.ndim != 3:
        raise ValueError("Slice extraction requires a 3D volume.")
    if index < 0 or index >= volume.shape[axis]:
        raise ValueError("Slice index is outside the volume dimensions.")
    import numpy as np
    return np.take(volume, index, axis=axis)


def calculate_mask_volume_mm3(mask: Any, spacing_mm: Sequence[float]) -> float:
    import numpy as np

    if len(spacing_mm) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing_mm):
        raise ValueError("Three valid positive voxel-spacing values are required.")
    values = np.asarray(mask)
    if values.ndim != 3:
        raise ValueError("A 3D segmentation mask is required for volume calculation.")
    return float(np.count_nonzero(values) * np.prod(np.asarray(spacing_mm, dtype=float)))


def resample_volume(
    volume: Any,
    target_spacing_mm: Sequence[float],
    affine: Sequence[Sequence[float]],
    spatial_unit: str,
    is_label: bool = False,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    values = np.asarray(volume)
    unit_factors = {"meter": 1000.0, "mm": 1.0, "micron": 0.001}
    factor = unit_factors.get(spatial_unit)
    if factor is None:
        raise ValueError("A known spatial unit (meter, mm, or micron) is required for resampling.")
    source_affine = np.asarray(affine, dtype=float).copy()
    if values.ndim != 3 or len(target_spacing_mm) != 3 or source_affine.shape != (4, 4):
        raise ValueError("Resampling requires a 3D volume, a 4x4 image affine, and three target spacing values.")
    if not np.isfinite(source_affine).all() or any(not np.isfinite(value) or value <= 0 for value in target_spacing_mm):
        raise ValueError("Image affine and target spacing must contain finite values; spacing must be positive.")
    source_affine[:3, :] *= factor
    source_spacing = np.linalg.norm(source_affine[:3, :3], axis=0)
    if np.any(source_spacing <= 0):
        raise ValueError("Image affine contains invalid voxel spacing.")
    direction_ras = source_affine[:3, :3] / source_spacing
    if not np.allclose(direction_ras.T @ direction_ras, np.eye(3), atol=1e-4):
        raise ValueError("Image affine contains shear; reorient or validate the image before resampling.")
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise RuntimeError("Resampling requires SimpleITK; install backend requirements.") from exc

    source = sitk.GetImageFromArray(np.transpose(values, (2, 1, 0)))
    ras_to_lps = np.diag([-1.0, -1.0, 1.0])
    direction_lps = ras_to_lps @ direction_ras
    source.SetSpacing(tuple(float(value) for value in source_spacing))
    source.SetDirection(tuple(direction_lps.ravel()))
    source.SetOrigin(tuple(ras_to_lps @ source_affine[:3, 3]))
    output_size = [
        max(1, int(round((size - 1) * source_spacing / target_spacing)) + 1)
        for size, source_spacing, target_spacing in zip(values.shape, source_spacing, target_spacing_mm)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(output_size)
    resampler.SetOutputSpacing(tuple(float(value) for value in target_spacing_mm))
    resampler.SetOutputOrigin(source.GetOrigin())
    resampler.SetOutputDirection(source.GetDirection())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    result = sitk.GetArrayFromImage(resampler.Execute(source))
    output_affine = source_affine.copy()
    output_affine[:3, :3] = direction_ras * np.asarray(target_spacing_mm, dtype=float)
    return np.transpose(result, (2, 1, 0)), {
        "dimensions": list(output_size),
        "voxel_spacing_mm": [float(value) for value in target_spacing_mm],
        "affine": output_affine.tolist(),
    }


def nifti_spacing_mm(image: Any) -> tuple[float, float, float] | None:
    unit, _ = image.header.get_xyzt_units()
    factors = {"meter": 1000.0, "mm": 1.0, "micron": 0.001}
    factor = factors.get(unit)
    if factor is None:
        return None
    spacing = tuple(float(value) * factor for value in image.header.get_zooms()[:3])
    if len(spacing) != 3 or any(not math.isfinite(value) or value <= 0 for value in spacing):
        return None
    return spacing


def _is_valid_affine(affine: Any) -> bool:
    import numpy as np

    matrix = np.asarray(affine, dtype=float)
    return bool(
        matrix.shape == (4, 4)
        and np.isfinite(matrix).all()
        and abs(float(np.linalg.det(matrix[:3, :3]))) > 1e-8
    )
