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

candidate = None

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

    selected = [
        roi for roi in getattr(ds, "ROIContourSequence", [])
        if names.get(int(roi.ReferencedROINumber)) == "tv"
    ]

    if not selected:
        continue

    refs = {
        str(image.ReferencedSOPInstanceUID)
        for roi in selected
        for contour in getattr(roi, "ContourSequence", [])
        for image in getattr(contour, "ContourImageSequence", [])
    }

    matched = [mri[uid] for uid in refs if uid in mri]
    series = {x.get("series_instance_uid") for x in matched}

    if refs and len(matched) == len(refs) and len(series) == 1:
        candidate = (selected, next(iter(series)))
        break

if candidate is None:
    raise RuntimeError("No suitable single-series TV candidate found.")

selected, series_uid = candidate

series_records = [
    x for x in records
    if x.get("modality") == "MR"
    and x.get("series_instance_uid") == series_uid
]

slices = {}
for item in series_records:
    p = paths.get(item["file_id"])
    if not p:
        continue

    image = pydicom.dcmread(p, stop_before_pixels=True)
    ipp = np.asarray(image.ImagePositionPatient, dtype=float)
    iop = np.asarray(image.ImageOrientationPatient, dtype=float)

    row_dir = iop[:3]
    col_dir = iop[3:]
    normal = np.cross(row_dir, col_dir)
    normal = normal / np.linalg.norm(normal)

    uid = str(image.SOPInstanceUID)
    slices[uid] = {
        "position": ipp,
        "projection": float(np.dot(ipp, normal)),
        "orientation": iop,
        "spacing": np.asarray(image.PixelSpacing, dtype=float),
        "rows": int(image.Rows),
        "columns": int(image.Columns),
        "normal": normal
    }

if not slices:
    raise RuntimeError("No MRI slices could be read.")

first = next(iter(slices.values()))
base_iop = first["orientation"]
base_spacing = first["spacing"]
base_normal = first["normal"]

orientation_errors = 0
pixel_spacing_errors = 0
contour_plane_errors = 0
missing_contour_refs = 0
contour_count = 0
contour_slice_positions = []

for uid, info in slices.items():
    if not np.allclose(info["orientation"], base_iop, atol=1e-5):
        orientation_errors += 1
    if not np.allclose(info["spacing"], base_spacing, atol=1e-5):
        pixel_spacing_errors += 1

for roi in selected:
    for contour in getattr(roi, "ContourSequence", []):
        contour_count += 1
        data = getattr(contour, "ContourData", [])
        images = getattr(contour, "ContourImageSequence", [])

        if not data or not images:
            missing_contour_refs += 1
            continue

        uid = str(images[0].ReferencedSOPInstanceUID)
        info = slices.get(uid)

        if info is None:
            missing_contour_refs += 1
            continue

        points = np.asarray(data, dtype=float).reshape(-1, 3)
        delta = points - info["position"]
        distances = np.abs(delta @ info["normal"])

        if float(distances.max()) > 0.1:
            contour_plane_errors += 1

        contour_slice_positions.append(info["projection"])

ordered = sorted(x["projection"] for x in slices.values())
gaps = np.diff(ordered)
positive_gaps = gaps[gaps > 1e-5]

print("\nMRI SLICE SPACING VALIDATION")
print("MRI slices read:", len(slices))
print("Unique slice positions:", len(set(round(x, 4) for x in ordered)))
print("Orientation inconsistencies:", orientation_errors)
print("Pixel spacing inconsistencies:", pixel_spacing_errors)

if len(positive_gaps):
    print("Minimum slice gap (mm):", round(float(positive_gaps.min()), 4))
    print("Median slice gap (mm):", round(float(np.median(positive_gaps)), 4))
    print("Maximum slice gap (mm):", round(float(positive_gaps.max()), 4))
    print("Distinct rounded slice gaps:", len(set(round(float(x), 4) for x in positive_gaps)))
else:
    print("Slice gaps: unavailable")

print("\nTV CONTOUR POSITION VALIDATION")
print("Contours inspected:", contour_count)
print("Contours with missing references:", missing_contour_refs)
print("Contours with plane errors:", contour_plane_errors)

if contour_slice_positions:
    print("Contour slice positions:", len(set(round(x, 4) for x in contour_slice_positions)))
    print("Contour position range (mm):",
          round(min(contour_slice_positions), 4),
          "to",
          round(max(contour_slice_positions), 4))

print("\nOriginal DICOM files modified: No")
