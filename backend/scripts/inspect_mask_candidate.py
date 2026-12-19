import json
import hashlib
from pathlib import Path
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

    series_uid = next(iter(series))
    series_records = [
        x for x in records
        if x.get("modality") == "MR"
        and x.get("series_instance_uid") == series_uid
    ]

    geometries = []
    for item in series_records:
        p = paths.get(item["file_id"])
        if not p:
            continue
        image = pydicom.dcmread(p, stop_before_pixels=True)
        geometries.append((
            tuple(image.ImageOrientationPatient),
            tuple(image.PixelSpacing),
            int(image.Rows),
            int(image.Columns)
        ))

    print("\nTV CANDIDATE FOUND")
    print("Contours:", sum(len(x.ContourSequence) for x in selected))
    print("Referenced MRI slices:", len(refs))
    print("Matched MRI slices:", len(matched))
    print("MRI series slices:", len(series_records))
    print("Slices with readable geometry:", len(geometries))
    print("Distinct geometry configurations:", len(set(geometries)))
    print("All references matched:", len(matched) == len(refs))
    print("Single MRI series:", len(series) == 1)
    print("Consistent geometry:", bool(geometries) and len(set(geometries)) == 1)
    print("Original DICOM files modified: No")

    found = True
    break

if not found:
    print("No suitable single-series TV candidate found.")
