import json
import hashlib
from pathlib import Path
import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA = ROOT.parent
audit = json.loads((DATA / "dataset_audit.json").read_text(encoding="utf-8"))
records = audit["records"]

paths = {}
for p in ROOT.rglob("*"):
    if p.is_file():
        fid = hashlib.sha256(
            p.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
        ).hexdigest()[:20]
        paths[fid] = p

mri = {
    x["sop_instance_uid"]: x
    for x in records
    if x.get("modality") == "MR" and x.get("sop_instance_uid")
}

candidate_series = None

for record in records:
    if record.get("object_type") != "rt_structure_set":
        continue

    path = paths.get(record["file_id"])
    if not path:
        continue

    ds = pydicom.dcmread(path, stop_before_pixels=True)
    names = {
        int(x.ROINumber): str(x.ROIName).strip().casefold()
        for x in getattr(ds, "StructureSetROISequence", [])
    }

    for roi in getattr(ds, "ROIContourSequence", []):
        if names.get(int(roi.ReferencedROINumber)) != "tv":
            continue

        refs = {
            str(im.ReferencedSOPInstanceUID)
            for c in roi.ContourSequence
            for im in getattr(c, "ContourImageSequence", [])
        }

        if not refs or any(uid not in mri for uid in refs):
            continue

        series = {mri[uid].get("series_instance_uid") for uid in refs}
        if len(series) == 1:
            candidate_series = next(iter(series))
            break

    if candidate_series:
        break

if not candidate_series:
    raise RuntimeError("No suitable TV candidate found.")

slices = []

for record in records:
    if record.get("modality") != "MR":
        continue
    if record.get("series_instance_uid") != candidate_series:
        continue

    path = paths.get(record["file_id"])
    ds = pydicom.dcmread(path, stop_before_pixels=True)

    orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
    position = np.asarray(ds.ImagePositionPatient, dtype=float)
    spacing = np.asarray(ds.PixelSpacing, dtype=float)

    row_direction = orientation[:3]
    column_direction = orientation[3:]
    normal = np.cross(row_direction, column_direction)

    slices.append({
        "position": float(np.dot(position, normal)),
        "orientation": orientation,
        "spacing": spacing,
        "shape": (int(ds.Rows), int(ds.Columns)),
        "thickness": float(getattr(ds, "SliceThickness", 0))
    })

slices.sort(key=lambda x: x["position"])

positions = np.array([x["position"] for x in slices])
gaps = np.diff(positions)

reference_orientation = slices[0]["orientation"]
reference_spacing = slices[0]["spacing"]
reference_shape = slices[0]["shape"]

orientation_errors = sum(
    not np.allclose(x["orientation"], reference_orientation, atol=1e-5)
    for x in slices
)

spacing_errors = sum(
    not np.allclose(x["spacing"], reference_spacing, atol=1e-5)
    for x in slices
)

shape_errors = sum(x["shape"] != reference_shape for x in slices)

print("\n3D SPATIAL ORDER VALIDATION")
print("Slices:", len(slices))
print("Unique slice positions:", len(np.unique(np.round(positions, 5))))
print("Orientation inconsistencies:", orientation_errors)
print("Pixel spacing inconsistencies:", spacing_errors)
print("Image shape inconsistencies:", shape_errors)
print("Minimum slice gap (mm):", round(float(gaps.min()), 5))
print("Median slice gap (mm):", round(float(np.median(gaps)), 5))
print("Maximum slice gap (mm):", round(float(gaps.max()), 5))
print("Spatial ordering:", "Ascending" if np.all(gaps > 0) else "CHECK REQUIRED")
print("Original DICOM files modified: No")
