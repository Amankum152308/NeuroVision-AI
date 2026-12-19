import json
import hashlib
from pathlib import Path
import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA = ROOT.parent
audit = json.loads((DATA / "dataset_audit.json").read_text(encoding="utf-8"))

paths = {}
for p in ROOT.rglob("*"):
    if p.is_file():
        fid = hashlib.sha256(
            p.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
        ).hexdigest()[:20]
        paths[fid] = p

mri = {
    x["sop_instance_uid"]: x
    for x in audit["records"]
    if x.get("modality") == "MR" and x.get("sop_instance_uid")
}

for record in audit["records"]:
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

        if not refs or any(u not in mri for u in refs):
            continue

        if len({mri[u].get("series_instance_uid") for u in refs}) != 1:
            continue

        print("\nEXACT DUPLICATE COORDINATES")

        for n, contour in enumerate(roi.ContourSequence, 1):
            points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3)
            seen = {}

            for i, point in enumerate(points):
                key = tuple(point)
                if key in seen:
                    print(
                        f"Contour {n}: repeated indices "
                        f"{seen[key]} and {i}; coordinate={key}"
                    )
                else:
                    seen[key] = i

        print("\nOriginal DICOM files modified: No")
        raise SystemExit

print("No suitable TV candidate found.")
