import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
import pydicom

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA = ROOT.parent
audit = json.loads((DATA / "dataset_audit.json").read_text(encoding="utf-8"))

targets = {
    x["file_id"] for x in audit["records"]
    if x["object_type"] == "rt_structure_set"
}

roi_stats = defaultdict(lambda: {
    "files": 0,
    "total_contours": 0,
    "geometric_types": Counter(),
    "interpreted_types": Counter()
})

errors = 0
inspected = 0

for path in ROOT.rglob("*"):
    if not path.is_file():
        continue

    fid = hashlib.sha256(
        path.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
    ).hexdigest()[:20]

    if fid not in targets:
        continue

    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        names = {
            int(x.ROINumber): str(x.ROIName).strip()
            for x in getattr(ds, "StructureSetROISequence", [])
        }

        observations = {}
        for obs in getattr(ds, "RTROIObservationsSequence", []):
            observations[int(obs.ReferencedROINumber)] = str(
                getattr(obs, "RTROIInterpretedType", "NOT_SPECIFIED")
            )

        seen = set()
        for item in getattr(ds, "ROIContourSequence", []):
            number = int(item.ReferencedROINumber)
            name = names.get(number, f"ROI_{number}")
            key = name.casefold()
            stats = roi_stats[key]

            if key not in seen:
                stats["files"] += 1
                seen.add(key)

            seq = getattr(item, "ContourSequence", [])
            stats["total_contours"] += len(seq)

            for contour in seq:
                stats["geometric_types"][str(
                    getattr(contour, "ContourGeometricType", "UNKNOWN")
                )] += 1

            stats["interpreted_types"][observations.get(
                number, "NOT_SPECIFIED"
            )] += 1

        inspected += 1

    except Exception:
        errors += 1

report = {
    "rtstruct_files_found": len(targets),
    "files_inspected": inspected,
    "read_errors": errors,
    "roi_summary": [
        {
            "roi_name": key,
            "files": value["files"],
            "total_contours": value["total_contours"],
            "geometric_types": dict(value["geometric_types"]),
            "interpreted_types": dict(value["interpreted_types"])
        }
        for key, value in sorted(
            roi_stats.items(),
            key=lambda x: x[1]["files"],
            reverse=True
        )
    ]
}

out = DATA / "segmentation_roi_summary.json"
out.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("RTSTRUCT files:", len(targets))
print("Successfully inspected:", inspected)
print("Read errors:", errors)
print("\nROI SUMMARY")
for item in report["roi_summary"]:
    print(
        f'{item["roi_name"]}: files={item["files"]}, '
        f'contours={item["total_contours"]}, '
        f'types={item["interpreted_types"]}'
    )
print("\nReport saved:", out)
