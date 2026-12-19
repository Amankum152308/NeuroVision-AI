from __future__ import annotations

from pathlib import Path
from typing import Any


def build_surface_mesh(mask_path: Path, max_faces: int = 100000) -> dict[str, Any]:
    import nibabel as nib
    import numpy as np

    from .imaging import nifti_spacing_mm

    image = nib.as_closest_canonical(nib.load(str(mask_path)))
    spacing = nifti_spacing_mm(image)
    if image.ndim != 3 or spacing is None:
        raise ValueError("Segmentation must have 3D geometry with known physical units.")
    mask = np.asarray(image.dataobj) > 0
    if not mask.any():
        raise ValueError("Segmentation mask is empty; no surface can be reconstructed.")
    coordinates = np.where(mask)
    lower = np.maximum(np.min(coordinates, axis=1) - 1, 0)
    upper = np.minimum(np.max(coordinates, axis=1) + 2, mask.shape)
    cropped = mask[
        lower[0]:upper[0],
        lower[1]:upper[1],
        lower[2]:upper[2],
    ]
    if cropped.size > 16000000:
        raise ValueError("Segmentation region is too large for safe surface reconstruction.")

    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise RuntimeError("3D surface reconstruction requires scikit-image; install backend/requirements-ml.txt.") from exc

    padded = np.pad(cropped.astype(np.uint8), 1)
    vertices = faces = None
    for step_size in (1, 2, 4, 8):
        vertices, faces, _, _ = marching_cubes(padded, level=0.5, spacing=spacing, step_size=step_size)
        if len(faces) <= max_faces:
            break
    if vertices is None or faces is None or len(faces) > max_faces:
        raise ValueError("Surface mesh exceeds the configured complexity limit.")

    voxel_coordinates = vertices / np.asarray(spacing, dtype=float) + lower - 1
    unit_factor = {"meter": 1000.0, "mm": 1.0, "micron": 0.001}[image.header.get_xyzt_units()[0]]
    affine_mm = image.affine.copy()
    affine_mm[:3, :] *= unit_factor
    vertices = (affine_mm[:3, :3] @ voxel_coordinates.T).T + affine_mm[:3, 3]
    return {
        "vertices_mm": vertices.astype(float).tolist(),
        "faces": faces.astype(int).tolist(),
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "coordinate_system": "RAS millimeters",
    }
