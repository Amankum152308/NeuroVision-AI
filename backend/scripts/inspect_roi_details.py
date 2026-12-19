import json
import hashlib
from pathlib import Path
import pydicom

ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"
DATA = ROOT.parent

audit = json.loads((DATA / "dataset_audit.json").read_text(encoding="utf-8"))

targets = {
    x["file_id"] for x in audit["records"]
    if x["object_type"] == "rt_structure_set"
}

mri_sops = {
    x["sop_instance_uid"] for x in audit["records"]
    if x.get("modality") == "MR" and x.get("sop_instance_uid")
}

wanted = {"tv", "an", "tumour"}
shown = 0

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

        roi_defs = {
            int(x.ROINumber): x
            for x in getattr(ds, "StructureSetROISequence", [])
        }

        observations = {
            int(x.ReferencedROINumber): str(
                getattr(x, "RTROIInterpretedType", "")
            )
            for x in getattr(ds, "RTROIObservationsSequence", [])
        }

        found = []
        for item in getattr(ds, "ROIContourSequence", []):
            number = int(item.ReferencedROINumber)
            definition = roi_defs.get(number)
            if definition is None:
                continue

            name = str(getattr(definition, "ROIName", "")).strip()
            if name.casefold() not in wanted:
                continue

            contours = getattr(item, "ContourSequence", [])
            refs = {
                str(image.ReferencedSOPInstanceUID)
                for contour in contours
                for image in getattr(contour, "ContourImageSequence", [])
                if hasattr(image, "ReferencedSOPInstanceUID")
            }

            found.append({
                "name": name,
                "description": str(getattr(definition, "ROIDescription", "")),
                "generation": str(getattr(definition, "ROIGenerationAlgorithm", "")),
                "interpreted": observations.get(number, ""),
                "contours": len(contours),
                "contour_image_references": len(refs),
                "references_matching_mri": len(refs & mri_sops),
                "contours_with_points": sum(
                    1 for c in contours if hasattr(c, "ContourData")
                )
            })

        if found:
            shown += 1
            print(f"\nSAMPLE {shown}")
            for x in found:
                print(x)

        if shown >= 8:
            break

    except Exception as exc:
        print("A file could not be inspected:", type(exc).__name__)

print("\nSample files inspected:", shown)
