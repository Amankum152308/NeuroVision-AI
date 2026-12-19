import json
import hashlib
from pathlib import Path
import pydicom
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA = ROOT.parent

audit = json.loads(
    (DATA / "dataset_audit.json").read_text(encoding="utf-8")
)

paths = {}
for p in ROOT.rglob("*"):
    if p.is_file():
        fid = hashlib.sha256(
            p.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
        ).hexdigest()[:20]
        paths[fid] = p

records = audit["records"]

mri = {
    x["sop_instance_uid"]: x
    for x in records
    if x.get("modality") == "MR" and x.get("sop_instance_uid")
}

candidate_series = None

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

    for roi in getattr(ds, "ROIContourSequence", []):
        if names.get(int(roi.ReferencedROINumber)) != "tv":
            continue

        refs = {
            str(im.ReferencedSOPInstanceUID)
            for c in getattr(roi, "ContourSequence", [])
            for im in getattr(c, "ContourImageSequence", [])
        }

        if not refs or any(uid not in mri for uid in refs):
            continue

        series = {
            mri[uid].get("series_instance_uid")
            for uid in refs
        }

        if len(series) == 1:
            candidate_series = next(iter(series))
            break

    if candidate_series:
        break

if not candidate_series:
    raise RuntimeError("No suitable TV candidate found.")

series_records = [
    x for x in records
    if x.get("modality") == "MR"
    and x.get("series_instance_uid") == candidate_series
]

print("\nMRI PIXEL DATA VALIDATION")
print("MRI series slices:", len(series_records))

shapes = set()
dtypes = set()
errors = 0
readable = 0

for record in series_records:
    path = paths.get(record["file_id"])

    try:
        image = pydicom.dcmread(path)
        pixels = image.pixel_array

        shapes.add(pixels.shape)
        dtypes.add(str(pixels.dtype))

        if not np.isfinite(pixels).all():
            errors += 1
            continue

        readable += 1

    except Exception as exc:
        errors += 1
        print("Read error:", type(exc).__name__)

print("Readable pixel slices:", readable)
print("Unique pixel shapes:", shapes)
print("Pixel data types:", dtypes)
print("Pixel read errors:", errors)
print("Original DICOM files modified: No")

report = {
    "series_slices": len(series_records),
    "readable_slices": readable,
    "pixel_shapes": [list(x) for x in shapes],
    "pixel_dtypes": sorted(dtypes),
    "pixel_read_errors": errors
}

(DATA / "mri_pixel_validation.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("Report saved:", DATA / "mri_pixel_validation.json")
