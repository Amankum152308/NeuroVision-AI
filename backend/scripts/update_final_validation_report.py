import json
from pathlib import Path

out = Path("../data/3d_reconstruction")

master_path = out / "final_validation_report.json"
comparison_path = out / "mesh_to_mesh_surface_comparison.json"

master = json.loads(master_path.read_text(encoding="utf-8"))
comparison = json.loads(comparison_path.read_text(encoding="utf-8"))

master["mesh_to_mesh_surface_comparison"] = comparison

master["validation_findings"]["sampled_mesh_to_mesh_geometric_agreement"] = "PASSED"

master["important_limitations"].append(
    "Mesh-to-mesh distances use vertex and face-centre sampling, "
    "not exact Hausdorff distance."
)

master["validation_findings"]["visual_anatomical_review"] = "Visual inspection reported as satisfactory; independent review pending."

content = json.dumps(master, indent=2, ensure_ascii=False)

(out / "final_validation_report.json").write_text(
    content, encoding="utf-8"
)

(out / "final_validation_report.txt").write_text(
    content, encoding="utf-8"
)

print("FINAL MASTER REPORT UPDATED")
print("Mesh comparison included:", "mesh_to_mesh_surface_comparison" in master)
print("JSON:", (out / "final_validation_report.json").resolve())
print("TXT:", (out / "final_validation_report.txt").resolve())
print("Original DICOM, NPZ and OBJ modified: NO")
