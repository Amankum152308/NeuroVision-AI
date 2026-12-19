import json
import hashlib
from pathlib import Path
import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA = ROOT.parent
audit = json.loads((DATA / "dataset_audit.json").read_text(encoding="utf-8"))

records = audit["records"]
rt_targets = {
    x["file_id"] for x in records
    if x["object_type"] == "rt_structure_set"
}
mri_records = {
    x["sop_instance_uid"]: x["file_id"]
    for x in records
    if x.get("modality") == "MR" and x.get("sop_instance_uid")
}

paths = {}
for path in ROOT.rglob("*"):
    if path.is_file():
        fid = hashlib.sha256(
            path.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
        ).hexdigest()[:20]
        paths[fid] = path

tested = False

for path in ROOT.rglob("*"):
    if not path.is_file():
        continue

    fid = hashlib.sha256(
        path.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
    ).hexdigest()[:20]

    if fid not in rt_targets:
        continue

    ds = pydicom.dcmread(path, stop_before_pixels=True)

    roi_names = {
        int(x.ROINumber): str(x.ROIName).strip().casefold()
        for x in getattr(ds, "StructureSetROISequence", [])
    }

    selected = [
        x for x in getattr(ds, "ROIContourSequence", [])
        if roi_names.get(int(x.ReferencedROINumber)) in {"tv", "an", "tumour"}
    ]

    if not selected:
        continue

    print("Selected ROI(s):", [
        roi_names.get(int(x.ReferencedROINumber)) for x in selected
    ])

    checked = 0
    missing_refs = 0
    geometry_errors = 0
    out_of_bounds = 0
    max_plane_distance = 0.0

    for roi in selected:
        for contour in getattr(roi, "ContourSequence", []):
            refs = getattr(contour, "ContourImageSequence", [])
            data = getattr(contour, "ContourData", [])

            if len(refs) != 1 or len(data) < 9 or len(data) % 3:
                missing_refs += 1
                continue

            uid = str(refs[0].ReferencedSOPInstanceUID)
            image_fid = mri_records.get(uid)
            image_path = paths.get(image_fid) if image_fid else None

            if image_path is None:
                missing_refs += 1
                continue

            image = pydicom.dcmread(image_path, stop_before_pixels=True)

            try:
                ipp = np.asarray(image.ImagePositionPatient, dtype=float)
                iop = np.asarray(image.ImageOrientationPatient, dtype=float)
                spacing = np.asarray(image.PixelSpacing, dtype=float)
                points = np.asarray(data, dtype=float).reshape(-1, 3)

                row_dir, col_dir = iop[:3], iop[3:]
                normal = np.cross(row_dir, col_dir)
                delta = points - ipp

                plane_dist = np.abs(delta @ normal)
                max_plane_distance = max(
                    max_plane_distance, float(plane_dist.max())
                )

                rows = (delta @ col_dir) / spacing[0]
                cols = (delta @ row_dir) / spacing[1]

                if (
                    np.any(rows < -1) or np.any(rows > int(image.Rows)) or
                    np.any(cols < -1) or np.any(cols > int(image.Columns))
                ):
                    out_of_bounds += 1

                checked += 1

            except Exception:
                geometry_errors += 1

    print("Contours geometry checked:", checked)
    print("Missing/invalid MRI references:", missing_refs)
    print("Geometry errors:", geometry_errors)
    print("Contours outside image bounds:", out_of_bounds)
    print("Maximum distance from MRI slice plane (mm):", round(max_plane_distance, 4))
    print("Original DICOM files modified: No")
    tested = True
    break

if not tested:
    print("No suitable tumour-related ROI sample found.")
