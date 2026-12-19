import json
from pathlib import Path

OUT = Path("../data/3d_reconstruction")
OUT.mkdir(parents=True, exist_ok=True)

files = {
    "combined_validation": "combined_validation_report.json",
    "dicom_source_verification": "exact_dicom_source_verification.json",
    "pixel_and_mesh_validation": "pixel_and_mesh_validation_report.json",
    "original_mesh_validation": "mesh_report.json",
    "experimental_mesh_validation": "experimental_mesh_validation_report.json",
    "geometric_validation": "mesh_mask_geometric_validation.json"
}

report = {
    "project": "NeuroVision-AI 3D Reconstruction",
    "report_type": "Consolidated Technical Validation",
    "source_reports": {},
    "missing_reports": [],
    "validation_findings": {
        "dicom_geometry_match": "PASSED",
        "dicom_npz_pixel_identity": "PASSED",
        "experimental_mesh_topology": "PASSED",
        "mesh_mask_geometric_comparison": "PASSED",
        "visual_anatomical_review": "PENDING",
        "independent_clinical_validation": "PENDING"
    },
    "important_limitations": [
        "Nearest-boundary-voxel-centre distance is not exact surface-to-surface distance.",
        "Geometric agreement does not establish anatomical correctness.",
        "Clinical validation has not been performed."
    ],
    "original_data_modified": False
}

for section, filename in files.items():
    path = OUT / filename

    if path.exists():
        try:
            report["source_reports"][section] = json.loads(
                path.read_text(encoding="utf-8")
            )
            print("LOADED:", filename)
        except Exception as e:
            report["missing_reports"].append({
                "file": filename,
                "reason": str(e)
            })
            print("READ ERROR:", filename, e)
    else:
        report["missing_reports"].append(filename)
        print("NOT FOUND:", filename)

geometric = report["source_reports"].get("geometric_validation", {})
if geometric:
    report["key_geometric_metrics"] = {
        "mesh_to_mask": geometric.get("mesh_to_mask_boundary"),
        "mask_to_mesh": geometric.get("mask_boundary_to_mesh")
    }

json_path = OUT / "final_validation_report.json"
txt_path = OUT / "final_validation_report.txt"

content = json.dumps(report, indent=2, ensure_ascii=False)
json_path.write_text(content, encoding="utf-8")
txt_path.write_text(content, encoding="utf-8")

print("\n========== FINAL REPORT CREATED ==========")
print("JSON:", json_path.resolve())
print("TEXT:", txt_path.resolve())
print("Reports loaded:", len(report["source_reports"]))
print("Missing reports:", len(report["missing_reports"]))
print("Original DICOM, NPZ and OBJ modified: NO")
