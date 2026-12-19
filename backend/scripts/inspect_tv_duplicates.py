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

    selected = [
        roi for roi in getattr(ds, "ROIContourSequence", [])
        if names.get(int(roi.ReferencedROINumber)) == "tv"
    ]

    if not selected:
        continue

    refs = {
        str(im.ReferencedSOPInstanceUID)
        for roi in selected
        for c in getattr(roi, "ContourSequence", [])
        for im in getattr(c, "ContourImageSequence", [])
    }

    matched = [mri[u] for u in refs if u in mri]
    if not refs or len(matched) != len(refs):
        continue
    if len({x.get("series_instance_uid") for x in matched}) != 1:
        continue

    print("\nTV DUPLICATE POINT INSPECTION")

    for index, roi in enumerate(selected, 1):
        for number, contour in enumerate(
            getattr(roi, "ContourSequence", []), 1
        ):
            points = np.asarray(
                contour.ContourData, dtype=float
            ).reshape(-1, 3)

            unique_count = len(np.unique(points, axis=0))
            endpoint_repeat = (
                len(points) > 1 and np.allclose(points[0], points[-1])
            )

            adjacent_repeats = sum(
                np.allclose(points[i], points[i + 1])
                for i in range(len(points) - 1)
            )

            print(
                f"Contour {number}: "
                f"points={len(points)}, "
                f"unique={unique_count}, "
                f"first_equals_last={endpoint_repeat}, "
                f"adjacent_duplicates={adjacent_repeats}"
            )

    print("\nOriginal DICOM files modified: No")
    break
else:
    print("No suitable TV candidate found.")
