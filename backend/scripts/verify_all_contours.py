import json
import hashlib
from pathlib import Path
from collections import defaultdict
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

path_by_id = {}
for path in ROOT.rglob("*"):
    if path.is_file():
        fid = hashlib.sha256(
            path.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
        ).hexdigest()[:20]
        if fid in rt_targets or fid in set(mri_records.values()):
            path_by_id[fid] = path

image_cache = {}
stats = defaultdict(lambda: {
    "contours": 0,
    "checked": 0,
    "missing_refs": 0,
    "geometry_errors": 0,
    "out_of_bounds": 0,
    "plane_mismatches": 0,
    "max_plane_distance_mm": 0.0
})

files_inspected = 0
read_errors = 0

for fid in rt_targets:
    path = path_by_id.get(fid)
    if path is None:
        read_errors += 1
        continue

    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        names = {
            int(x.ROINumber): str(x.ROIName).strip().casefold()
            for x in getattr(ds, "StructureSetROISequence", [])
        }

        for roi in getattr(ds, "ROIContourSequence", []):
            name = names.get(int(roi.ReferencedROINumber), "unknown")
            if name not in {"tv", "an", "tumour"}:
                continue

            s = stats[name]

            for contour in getattr(roi, "ContourSequence", []):
                s["contours"] += 1
                refs = getattr(contour, "ContourImageSequence", [])
                data = getattr(contour, "ContourData", [])

                if len(refs) != 1 or len(data) < 9 or len(data) % 3:
                    s["missing_refs"] += 1
                    continue

                uid = str(refs[0].ReferencedSOPInstanceUID)
                image_fid = mri_records.get(uid)
                image_path = path_by_id.get(image_fid) if image_fid else None

                if image_path is None:
                    s["missing_refs"] += 1
                    continue

                try:
                    if uid not in image_cache:
                        image = pydicom.dcmread(
                            image_path, stop_before_pixels=True
                        )
                        image_cache[uid] = (
                            np.asarray(image.ImagePositionPatient, dtype=float),
                            np.asarray(image.ImageOrientationPatient, dtype=float),
                            np.asarray(image.PixelSpacing, dtype=float),
                            int(image.Rows),
                            int(image.Columns)
                        )

                    ipp, iop, spacing, rows_count, cols_count = image_cache[uid]
                    points = np.asarray(data, dtype=float).reshape(-1, 3)
                    row_dir, col_dir = iop[:3], iop[3:]
                    normal = np.cross(row_dir, col_dir)
                    delta = points - ipp

                    plane_dist = np.abs(delta @ normal)
                    max_dist = float(plane_dist.max())
                    s["max_plane_distance_mm"] = max(
                        s["max_plane_distance_mm"], max_dist
                    )

                    if max_dist > 0.1:
                        s["plane_mismatches"] += 1

                    row = (delta @ col_dir) / spacing[0]
                    col = (delta @ row_dir) / spacing[1]

                    if (
                        np.any(row < -1) or np.any(row > rows_count) or
                        np.any(col < -1) or np.any(col > cols_count)
                    ):
                        s["out_of_bounds"] += 1

                    s["checked"] += 1

                except Exception:
                    s["geometry_errors"] += 1

        files_inspected += 1

    except Exception:
        read_errors += 1

report = {
    "rtstruct_files_found": len(rt_targets),
    "rtstruct_files_inspected": files_inspected,
    "read_errors": read_errors,
    "roi_geometry": {
        name: {
            **values,
            "max_plane_distance_mm": round(
                values["max_plane_distance_mm"], 4
            )
        }
        for name, values in stats.items()
    }
}

out = DATA / "segmentation_geometry_audit.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("RTSTRUCT files:", len(rt_targets))
print("Files inspected:", files_inspected)
print("Read errors:", read_errors)

for name, values in report["roi_geometry"].items():
    print("\nROI:", name)
    for key, value in values.items():
        print(f"  {key}: {value}")

print("\nReport saved:", out)
