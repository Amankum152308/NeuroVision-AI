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

report = {
    "contours": 0,
    "closed_planar": 0,
    "other_geometries": 0,
    "insufficient_points": 0,
    "duplicate_points": 0,
    "zero_area": 0,
    "missing_references": 0,
    "invalid_data": 0,
    "valid_polygons": 0
}

found = False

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

    if not refs or len(matched) != len(refs) or len(series) != 1:
        continue

    for roi in selected:
        for contour in getattr(roi, "ContourSequence", []):
            report["contours"] += 1

            geometry = str(getattr(contour, "ContourGeometricType", ""))
            if geometry == "CLOSED_PLANAR":
                report["closed_planar"] += 1
            else:
                report["other_geometries"] += 1

            data = getattr(contour, "ContourData", [])
            images = getattr(contour, "ContourImageSequence", [])

            if not images or str(images[0].ReferencedSOPInstanceUID) not in mri:
                report["missing_references"] += 1
                continue

            try:
                points = np.asarray(data, dtype=float).reshape(-1, 3)

                if not np.all(np.isfinite(points)):
                    raise ValueError("Non-finite points")

                if len(points) < 3:
                    report["insufficient_points"] += 1
                    continue

                unique_points = np.unique(points, axis=0)
                if len(unique_points) != len(points):
                    report["duplicate_points"] += 1

                # Calculate polygon area in its 3D plane.
                centered = points - points.mean(axis=0)
                _, singular, vh = np.linalg.svd(centered, full_matrices=False)

                if len(singular) < 2 or singular[1] < 1e-8:
                    report["zero_area"] += 1
                    continue

                projected = centered @ vh[:2].T
                x = projected[:, 0]
                y = projected[:, 1]

                area = abs(
                    np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))
                ) / 2.0

                if area < 1e-6:
                    report["zero_area"] += 1
                    continue

                report["valid_polygons"] += 1

            except Exception:
                report["invalid_data"] += 1

    found = True
    break

if not found:
    raise RuntimeError("No suitable TV candidate found.")

out = DATA / "tv_polygon_validation.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\nTV POLYGON VALIDATION")
for key, value in report.items():
    print(f"{key}: {value}")

print("\nReport saved:", out)
print("Original DICOM files modified: No")
