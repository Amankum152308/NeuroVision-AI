from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ..services.imaging import calculate_mask_volume_mm3, load_nifti_volume, normalize_volume
from .data import resize_slice, restore_mask
from .model import build_unet


def run_nifti_inference(
    image_path: Path,
    checkpoint_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        raise ValueError("No trained model checkpoint is available.")
    import torch

    image, geometry = load_nifti_volume(image_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("The model checkpoint is not in the supported NeuroVision format.")
    model = build_unet().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    normalized = normalize_volume(image)
    prediction = np.zeros(image.shape, dtype=np.uint8)
    with torch.no_grad():
        for index in range(image.shape[2]):
            current_slice = normalized[:, :, index]
            logits = model(resize_slice(current_slice).to(device))
            predicted_slice = (logits.argmax(dim=1)[0].cpu().numpy() == 1).astype(np.uint8)
            prediction[:, :, index] = restore_mask(predicted_slice, current_slice.shape)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = nib.Nifti1Header()
    header.set_data_dtype(np.uint8)
    header.set_xyzt_units(geometry["spatial_unit"])
    nib.save(nib.Nifti1Image(prediction, np.asarray(geometry["affine"]), header), str(output_path))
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
    }
