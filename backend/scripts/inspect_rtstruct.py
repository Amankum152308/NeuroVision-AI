import json
from pathlib import Path
import hashlib
import pydicom

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
AUDIT = ROOT.parent / "dataset_audit.json"

data = json.loads(AUDIT.read_text(encoding="utf-8"))
targets = {
    x["file_id"]: x
    for x in data["records"]
    if x["object_type"] == "rt_structure_set"
}

print("RTSTRUCT files found:", len(targets))

shown = 0
for path in ROOT.rglob("*"):
    if not path.is_file():
        continue

    file_id = hashlib.sha256(
        path.relative_to(ROOT).as_posix().encode("utf-8", errors="replace")
    ).hexdigest()[:20]

    if file_id not in targets:
        continue

    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        rois = {
            int(x.ROINumber): str(x.ROIName)
            for x in getattr(ds, "StructureSetROISequence", [])
        }

        contours = getattr(ds, "ROIContourSequence", [])
        print("\nRTSTRUCT", shown + 1)
        print("ROI names:", list(rois.values()))
        for item in contours:
            number = int(item.ReferencedROINumber)
            count = len(getattr(item, "ContourSequence", []))
            types = sorted({
                str(c.ContourGeometricType)
                for c in getattr(item, "ContourSequence", [])
            })
            print("ROI:", rois.get(number, "Unknown"),
                  "| Contours:", count, "| Types:", types)

        shown += 1
        if shown >= 5:
            break

    except Exception as exc:
        print("Read error:", type(exc).__name__)

print("\nInspected:", shown)
