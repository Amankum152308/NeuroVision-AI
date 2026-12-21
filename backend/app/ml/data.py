from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ..services.imaging import nifti_spacing_mm, normalize_volume


def load_nifti_pair(root: Path, image_relative: str, mask_relative: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    source_image = nib.load(str(root / image_relative))
    source_mask = nib.load(str(root / mask_relative))
    if source_image.ndim != 3 or source_mask.ndim != 3 or source_image.shape != source_mask.shape:
        raise ValueError(f"Image and mask must have matching 3D shapes: {image_relative}")
    if not np.allclose(source_image.affine, source_mask.affine, rtol=0.0, atol=1e-4):
        raise ValueError(f"Image and mask affine geometry differ: {image_relative}")
    image_spacing = nifti_spacing_mm(source_image)
    mask_spacing = nifti_spacing_mm(source_mask)
    if image_spacing is None or mask_spacing is None or not np.allclose(
        image_spacing, mask_spacing, rtol=0.0, atol=1e-4
    ):
        raise ValueError(f"Image and mask must have matching known millimeter spacing: {image_relative}")

    image = nib.as_closest_canonical(source_image)
    mask = nib.as_closest_canonical(source_mask)
    image_data = np.asarray(image.dataobj, dtype=np.float32)
    mask_data = np.asarray(mask.dataobj, dtype=np.float32)
    if not np.isfinite(image_data).all() or not np.isfinite(mask_data).all():
        raise ValueError(f"Image and mask must contain only finite voxel values: {image_relative}")
    labels = np.unique(mask_data)
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError(f"Binary segmentation labels must be 0 or 1: {mask_relative}")

    spacing = nifti_spacing_mm(image)
    if spacing is None:
        raise ValueError(f"Image has unknown or invalid physical units: {image_relative}")
    return normalize_volume(image_data), mask_data.astype(np.uint8), spacing


def load_pairs(summary: dict[str, Any], dataset_root: Path, split: str) -> list[dict[str, Any]]:
    selected = []
    for pair in summary.get("paired_nifti", []):
        if pair.get("split") != split or not pair.get("geometry_matches"):
            continue
        image, mask, spacing = load_nifti_pair(dataset_root, pair["image"], pair["mask"])
        selected.append({
            "image": image,
            "mask": mask,
            "spacing": spacing,
            "subject_key": pair["subject_key"],
            "image_path": pair["image"],
            "mask_path": pair["mask"],
        })
    return selected


def slices_from_pairs(pairs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    images = []
    masks = []
    for pair in pairs:
        for index in range(pair["image"].shape[2]):
            images.append(pair["image"][:, :, index])
            masks.append(pair["mask"][:, :, index])
    if not images:
        raise ValueError("No valid slices were found for this dataset split.")
    return np.asarray(images, dtype=np.float32), np.asarray(masks, dtype=np.int64)


def resize_slice(image: np.ndarray, size: tuple[int, int] = (256, 256)):
    import torch
    import torch.nn.functional as functional

    tensor = torch.as_tensor(image, dtype=torch.float32)[None, None]
    return functional.interpolate(tensor, size=size, mode="bilinear", align_corners=False)


def restore_mask(mask: np.ndarray, size: tuple[int, int]):
    import torch
    import torch.nn.functional as functional

    tensor = torch.as_tensor(mask, dtype=torch.float32)[None, None]
    resized = functional.interpolate(tensor, size=size, mode="nearest")
    return resized[0, 0].to(torch.uint8).cpu().numpy()
