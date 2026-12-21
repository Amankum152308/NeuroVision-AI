from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ..services.imaging import calculate_mask_volume_mm3, load_nifti_volume, normalize_volume
from .training import load_compatible_checkpoint


def run_nifti_inference(
    image_path: Path,
    checkpoint_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Inference requires PyTorch; install backend/requirements-ml.txt.") from exc

    image, geometry = load_nifti_volume(image_path)
    if not image.size:
        raise ValueError("NIfTI image contains no voxels.")
    normalized = normalize_volume(image)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_compatible_checkpoint(checkpoint_path, device=device)
    model.eval()
    patch_size = tuple(int(value) for value in checkpoint["config"].get("patch_size", ()))
    if len(patch_size) != 3 or any(size < 8 or size % 8 for size in patch_size):
        raise ValueError("The trained checkpoint has invalid 3D patch dimensions.")

    prediction = _predict_volume(model, normalized, patch_size, device, torch)
    if prediction.shape != image.shape or not np.isin(np.unique(prediction), (0, 1)).all():
        raise ValueError("Model inference produced an invalid segmentation volume.")

    reference = nib.as_closest_canonical(nib.load(str(image_path)))
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1.0, 0.0)
    mask_image = nib.Nifti1Image(prediction, reference.affine, header)
    qform_code = int(reference.header["qform_code"]) or 1
    sform_code = int(reference.header["sform_code"]) or 1
    mask_image.set_qform(reference.affine, code=qform_code)
    mask_image.set_sform(reference.affine, code=sform_code)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.name}.{uuid.uuid4().hex}.tmp.nii.gz"
    )
    try:
        nib.save(mask_image, str(temporary_path))
        reloaded_mask = nib.load(str(temporary_path))
        reloaded_data = np.asarray(reloaded_mask.dataobj)
        if (
            reloaded_data.shape != image.shape
            or reloaded_data.dtype != np.uint8
            or not np.isin(np.unique(reloaded_data), (0, 1)).all()
            or not np.allclose(reloaded_mask.affine, reference.affine, rtol=0.0, atol=1e-4)
        ):
            raise ValueError("Saved segmentation mask failed NIfTI geometry or label validation.")
        if output_path.exists():
            raise FileExistsError("The target mask path already exists; no existing mask was overwritten.")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    spacing = geometry["voxel_spacing_mm"]
    volume_mm3 = calculate_mask_volume_mm3(prediction, spacing)
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    checkpoint_digest = digest.hexdigest()[:12]
    return {
        "mask_path": str(output_path),
        "mask_filename": output_path.name,
        "tumour_volume_mm3": volume_mm3,
        "tumour_volume_ml": volume_mm3 / 1000.0,
        "model_version": checkpoint_digest,
        "dimensions": geometry["dimensions"],
        "voxel_spacing_mm": spacing,
        "segmentation_status": "completed",
        "mask_voxels": int(np.count_nonzero(prediction)),
        "device": str(device),
    }


def _predict_volume(
    model: Any,
    volume: np.ndarray,
    patch_size: tuple[int, int, int],
    device: Any,
    torch: Any,
) -> np.ndarray:
    padded_shape = tuple(max(size, patch) for size, patch in zip(volume.shape, patch_size))
    padding = [(0, padded - size) for size, padded in zip(volume.shape, padded_shape)]
    padded_volume = np.pad(volume, padding, mode="constant")
    probability_sum = np.zeros(padded_shape, dtype=np.float32)
    window_count = np.zeros(padded_shape, dtype=np.uint16)
    strides = tuple(max(8, int(patch * 0.75) // 8 * 8) for patch in patch_size)
    starts = [
        _window_starts(size, patch, stride)
        for size, patch, stride in zip(padded_shape, patch_size, strides)
    ]

    with torch.no_grad():
        for first in starts[0]:
            for second in starts[1]:
                for third in starts[2]:
                    slices = (
                        slice(first, first + patch_size[0]),
                        slice(second, second + patch_size[1]),
                        slice(third, third + patch_size[2]),
                    )
                    patch = np.ascontiguousarray(padded_volume[slices])
                    logits = model(torch.from_numpy(patch[None, None]).to(device))
                    probabilities = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
                    probability_sum[slices] += probabilities
                    window_count[slices] += 1

    averaged = probability_sum / np.maximum(window_count, 1)
    cropped = averaged[
        :volume.shape[0],
        :volume.shape[1],
        :volume.shape[2],
    ]
    return (cropped >= 0.5).astype(np.uint8)


def _window_starts(size: int, patch: int, stride: int) -> list[int]:
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    final = size - patch
    if starts[-1] != final:
        starts.append(final)
    return starts
