import json
import hashlib
from pathlib import Path

import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA = ROOT.parent
AUDIT = DATA / "dataset_audit.json"

audit = json.loads(AUDIT.read_text(encoding="utf-8"))
records = audit["records"]

paths = {}
for p in ROOT.rglob("*"):
    if p.is_file():
        fid = hashlib.sha256(
            p.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
        ).hexdigest()[:20]
        paths[fid] = p

mri_records = {
    x["sop_instance_uid"]: x
    for x in records
    if x.get("modality") == "MR" and x.get("sop_instance_uid")
}

# Find a TV ROI whose contours reference one MRI series.
selected_rt = None
selected_rois = []
selected_series = None

for record in records:
    if record.get("object_type") != "rt_structure_set":
        continue

    rt_path = paths.get(record["file_id"])
    if not rt_path:
        continue

    ds = pydicom.dcmread(rt_path, stop_before_pixels=True)

    names = {
        int(x.ROINumber): str(x.ROIName).strip().casefold()
        for x in getattr(ds, "StructureSetROISequence", [])
    }

    tv_rois = [
        roi for roi in getattr(ds, "ROIContourSequence", [])
        if names.get(int(roi.ReferencedROINumber)) == "tv"
    ]

    if not tv_rois:
        continue

    refs = {
        str(im.ReferencedSOPInstanceUID)
        for roi in tv_rois
        for contour in getattr(roi, "ContourSequence", [])
        for im in getattr(contour, "ContourImageSequence", [])
    }

    if not refs or any(uid not in mri_records for uid in refs):
        continue

    series = {
        mri_records[uid].get("series_instance_uid")
        for uid in refs
    }

    if len(series) != 1:
        continue

    selected_rt = rt_path
    selected_rois = tv_rois
    selected_series = next(iter(series))
    break

if selected_rt is None:
    raise RuntimeError("No suitable TV candidate found.")

# Load all MRI slices belonging to the selected series.
series_records = [
    r for r in records
    if r.get("modality") == "MR"
    and r.get("series_instance_uid") == selected_series
]

images = []

for record in series_records:
    path = paths.get(record["file_id"])
    if not path:
        raise RuntimeError("MRI file path missing.")

    ds = pydicom.dcmread(path)

    orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
    position = np.asarray(ds.ImagePositionPatient, dtype=float)
    spacing = np.asarray(ds.PixelSpacing, dtype=float)

    if orientation.size != 6 or spacing.size != 2:
        raise RuntimeError("Invalid MRI geometry.")

    row_direction = orientation[:3]
    column_direction = orientation[3:]
    normal = np.cross(row_direction, column_direction)
    normal = normal / np.linalg.norm(normal)

    pixels = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    pixels = pixels * slope + intercept

    images.append({
        "uid": str(ds.SOPInstanceUID),
        "position": position,
        "sort_position": float(np.dot(position, normal)),
        "orientation": orientation,
        "spacing": spacing,
        "shape": pixels.shape,
        "pixels": pixels,
        "normal": normal
    })

if len(images) != 80:
    raise RuntimeError(f"Expected 80 MRI slices, found {len(images)}.")

images.sort(key=lambda x: x["sort_position"])

reference = images[0]
orientation = reference["orientation"]
spacing = reference["spacing"]
shape = reference["shape"]
normal = reference["normal"]

for image in images:
    if image["shape"] != shape:
        raise RuntimeError("Inconsistent MRI image dimensions.")
    if not np.allclose(image["orientation"], orientation, atol=1e-5):
        raise RuntimeError("MRI orientation mismatch.")
    if not np.allclose(image["spacing"], spacing, atol=1e-5):
        raise RuntimeError("MRI pixel spacing mismatch.")

positions = np.array([x["sort_position"] for x in images])
gaps = np.diff(positions)

if not np.all(gaps > 0):
    raise RuntimeError("MRI slice ordering is not strictly ascending.")

if not np.allclose(gaps, np.median(gaps), atol=1e-3):
    raise RuntimeError("Non-uniform slice spacing detected.")

volume = np.stack([x["pixels"] for x in images]).astype(np.float32)
slice_index = {x["uid"]: i for i, x in enumerate(images)}

# Rasterize a polygon on its referenced MRI slice.
def rasterize_polygon(points, height, width):
    points = np.asarray(points, dtype=np.float64)

    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.any(np.abs(np.diff(points, axis=0)) > 1e-8, axis=1)
    points = points[keep]

    if len(points) > 1 and np.allclose(points[0], points[-1], atol=1e-8):
        points = points[:-1]

    if len(points) < 3:
        raise ValueError("Polygon has fewer than three distinct vertices.")

    x = points[:, 0]
    y = points[:, 1]

    yy, xx = np.mgrid[0:height, 0:width]
    inside = np.zeros((height, width), dtype=bool)
    boundary = np.zeros((height, width), dtype=bool)

    for i in range(len(points)):
        j = (i + 1) % len(points)

        x1, y1 = x[i], y[i]
        x2, y2 = x[j], y[j]

        dx = x2 - x1
        dy = y2 - y1

        cross = (xx - x1) * dy - (yy - y1) * dx
        dot = (xx - x1) * dx + (yy - y1) * dy
        length_sq = dx * dx + dy * dy

        if length_sq > 1e-16:
            boundary |= (
                (np.abs(cross) <= 1e-7)
                & (dot >= -1e-7)
                & (dot <= length_sq + 1e-7)
            )

        if abs(dy) > 1e-12:
            crosses_ray = ((y1 > yy) != (y2 > yy))
            intersection_x = x1 + (yy - y1) * dx / dy
            inside ^= crosses_ray & (xx < intersection_x)

    return inside | boundary

mask = np.zeros(volume.shape, dtype=np.uint8)
contours_processed = 0
max_plane_error = 0.0

for roi in selected_rois:
    for contour in getattr(roi, "ContourSequence", []):
        refs = getattr(contour, "ContourImageSequence", [])

        if len(refs) != 1:
            raise RuntimeError("Contour must reference exactly one MRI slice.")

        uid = str(refs[0].ReferencedSOPInstanceUID)
        if uid not in slice_index:
            raise RuntimeError("Contour reference is outside selected MRI series.")

        index = slice_index[uid]
        image = images[index]

        patient_points = np.asarray(
            contour.ContourData, dtype=np.float64
        ).reshape(-1, 3)

        delta = patient_points - image["position"]

        plane_error = np.abs(delta @ image["normal"])
        max_plane_error = max(max_plane_error, float(plane_error.max()))

        if plane_error.max() > 0.1:
            raise RuntimeError("Contour does not match referenced MRI plane.")

        row_direction = image["orientation"][3:]
        column_direction = image["orientation"][:3]

        rows = (delta @ row_direction) / spacing[0]
        cols = (delta @ column_direction) / spacing[1]

        polygon = np.column_stack((cols, rows))

        slice_mask = rasterize_polygon(
            polygon, shape[0], shape[1]
        )

        mask[index] |= slice_mask.astype(np.uint8)
        contours_processed += 1

if contours_processed == 0:
    raise RuntimeError("No TV contours were reconstructed.")

# Affine maps voxel coordinates (column, row, slice) to patient coordinates.
slice_spacing = float(np.median(gaps))
affine = np.eye(4, dtype=np.float64)
affine[:3, 0] = orientation[:3] * spacing[1]
affine[:3, 1] = orientation[3:] * spacing[0]
affine[:3, 2] = normal * slice_spacing
affine[:3, 3] = reference["position"]

output = DATA / "exploratory_tv_reconstruction.npz"

np.savez_compressed(
    output,
    volume=volume,
    mask=mask,
    affine=affine,
    slice_positions=positions,
    pixel_spacing=spacing,
    slice_spacing=np.float64(slice_spacing)
)

report = {
    "status": "exploratory_reconstruction",
    "volume_shape": list(volume.shape),
    "mask_shape": list(mask.shape),
    "contours_processed": contours_processed,
    "mask_voxels": int(mask.sum()),
    "mask_slices": int(np.count_nonzero(mask.reshape(mask.shape[0], -1).sum(axis=1))),
    "slice_spacing_mm": slice_spacing,
    "max_contour_plane_error_mm": max_plane_error,
    "original_dicom_files_modified": False,
    "clinical_ground_truth_confirmed": False
}

(DATA / "exploratory_tv_reconstruction_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n3D RECONSTRUCTION COMPLETE")
for key, value in report.items():
    print(f"{key}: {value}")

print("\nSaved:", output)
print("Original DICOM files modified: No")
