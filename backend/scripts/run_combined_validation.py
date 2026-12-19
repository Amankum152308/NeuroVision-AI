import os, json, glob
from pathlib import Path
from collections import defaultdict
import numpy as np
import pydicom

BASE = Path("../data")
NPZ = BASE / "exploratory_tv_reconstruction.npz"
OUT = BASE / "3d_reconstruction"
OUT.mkdir(exist_ok=True)

report = {
    "report_type": "NeuroVision-AI Combined Validation",
    "dicom_series": [],
    "npz_validation": {},
    "mesh_files": [],
    "limitations": []
}

print("\n========== 1. NPZ VALIDATION ==========")
data = np.load(NPZ)
affine = data["affine"]
volume = data["volume"]
mask = data["mask"]
positions = data["slice_positions"]

report["npz_validation"] = {
    "volume_shape": list(volume.shape),
    "mask_shape": list(mask.shape),
    "affine": affine.tolist(),
    "slice_count": len(positions),
    "slice_spacing": float(data["slice_spacing"]),
    "pixel_spacing": data["pixel_spacing"].tolist(),
    "mask_voxels": int(np.count_nonzero(mask)),
    "mask_bounds": [
        np.argwhere(mask).min(axis=0).tolist(),
        np.argwhere(mask).max(axis=0).tolist()
    ] if np.any(mask) else None
}

print("Volume:", volume.shape)
print("Mask:", mask.shape)
print("Mask voxels:", np.count_nonzero(mask))
print("Affine:\n", affine)

print("\n========== 2. DICOM SERIES SCAN ==========")
groups = defaultdict(list)

for f in BASE.rglob("*.dcm"):
    try:
        d = pydicom.dcmread(f, stop_before_pixels=True)
        if getattr(d, "Modality", "") == "MR":
            groups[str(d.SeriesInstanceUID)].append((f, d))
    except Exception:
        continue

print("Total MR series:", len(groups))

npz_origin = affine[:3, 3]
npz_spacing = np.array(data["pixel_spacing"], dtype=float)

for uid, items in groups.items():
    d = items[0][1]
    try:
        rows, cols = int(d.Rows), int(d.Columns)
        spacing = np.array(d.PixelSpacing, dtype=float)
        iop = np.array(d.ImageOrientationPatient, dtype=float)
        positions_xyz = np.array(
            [x[1].ImagePositionPatient for x in items], dtype=float
        )
        normal = np.cross(iop[:3], iop[3:])
        projected = positions_xyz @ normal
        projected.sort()
        gaps = np.diff(projected)

        spacing_match = np.allclose(spacing, npz_spacing, atol=0.0001)
        dimension_match = (rows, cols) == volume.shape[1:]
        orientation_match = np.allclose(
            iop, [1, 0, 0, 0, 1, 0], atol=0.0001
        )
        slice_gap_match = (
            len(gaps) == 0 or np.allclose(
                np.abs(gaps), float(data["slice_spacing"]), atol=0.02
            )
        )

        score = sum([
            spacing_match,
            dimension_match,
            orientation_match,
            slice_gap_match,
            len(items) == volume.shape[0]
        ])

        item = {
            "uid": uid,
            "description": str(getattr(d, "SeriesDescription", "")),
            "files": len(items),
            "dimensions": [rows, cols],
            "pixel_spacing": spacing.tolist(),
            "orientation": iop.tolist(),
            "first_position": positions_xyz[0].tolist(),
            "last_position": positions_xyz[-1].tolist(),
            "slice_gap_match": bool(slice_gap_match),
            "dimension_match": bool(dimension_match),
            "spacing_match": bool(spacing_match),
            "orientation_match": bool(orientation_match),
            "score_out_of_5": score
        }
        report["dicom_series"].append(item)

    except Exception as e:
        continue

report["dicom_series"].sort(
    key=lambda x: (x["score_out_of_5"], x["files"]),
    reverse=True
)

for item in report["dicom_series"][:15]:
    print(
        "\nScore:", item["score_out_of_5"], "/5",
        "| Files:", item["files"],
        "| Description:", item["description"],
        "| UID:", item["uid"]
    )

print("\n========== 3. MESH FILE CHECK ==========")

for name in [
    "tv_surface_patient_coordinates.obj",
    "tv_surface_marching_cubes_experimental.obj",
    "tv_surface_marching_cubes_experimental.vtk",
    "mesh_report.json",
    "experimental_mesh_validation_report.json"
]:
    path = OUT / name
    info = {
        "file": name,
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else None
    }
    report["mesh_files"].append(info)
    print(name, "| Exists:", info["exists"], "| Size:", info["size_bytes"])

report["limitations"] = [
    "DICOM geometry score is a screening result, not proof of source identity.",
    "Resampling, cropping and registration may cause origin differences.",
    "Clinical validation has not been performed.",
    "Independent anatomical visual review remains pending."
]

report["status"] = "Combined technical screening completed; source identity and clinical validation pending."

json_path = OUT / "combined_validation_report.json"
txt_path = OUT / "combined_validation_summary.txt"

json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

with open(txt_path, "w", encoding="utf-8") as f:
    f.write("NEUROVISION-AI COMBINED VALIDATION\n")
    f.write("=" * 45 + "\n")
    f.write("MR series scanned: " + str(len(groups)) + "\n")
    f.write("NPZ volume: " + str(volume.shape) + "\n")
    f.write("Mask voxels: " + str(np.count_nonzero(mask)) + "\n")
    f.write("\nTOP DICOM CANDIDATES\n")
    for item in report["dicom_series"][:15]:
        f.write(
            f"\nScore: {item['score_out_of_5']}/5"
            f" | Files: {item['files']}"
            f" | {item['description']}"
            f" | UID: {item['uid']}\n"
        )
    f.write("\nSTATUS: " + report["status"] + "\n")
    for x in report["limitations"]:
        f.write("- " + x + "\n")

print("\n========== COMPLETE ==========")
print("DICOM series scanned:", len(groups))
print("JSON REPORT:", json_path.resolve())
print("TEXT REPORT:", txt_path.resolve())
print("Original DICOM/NPZ/OBJ files modified: NO")
print("STATUS:", report["status"])
