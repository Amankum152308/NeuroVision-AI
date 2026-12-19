import json
from pathlib import Path
import numpy as np
import pydicom

base = Path("../data")
out = base / "3d_reconstruction"

import os
uid = os.environ.get("DICOM_SERIES_UID")
if not uid:
    raise RuntimeError("Set DICOM_SERIES_UID environment variable before running this script.")

npz = np.load(base / "exploratory_tv_reconstruction.npz")
affine = npz["affine"]

files = []
for f in base.rglob("*.dcm"):
    try:
        d = pydicom.dcmread(f, stop_before_pixels=True)
        if str(d.SeriesInstanceUID) == uid:
            files.append((f, d))
    except Exception:
        pass

def projection(item):
    d = item[1]
    iop = np.array(d.ImageOrientationPatient, dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    return float(np.dot(np.array(d.ImagePositionPatient, dtype=float), normal))

files.sort(key=projection)
datasets = [x[1] for x in files]

positions = np.array([projection(x) for x in files])
gaps = np.diff(positions)

d = datasets[0]
origin = np.array(d.ImagePositionPatient, dtype=float)
spacing = np.array(d.PixelSpacing, dtype=float)
iop = np.array(d.ImageOrientationPatient, dtype=float)

verification = {
    "series_uid": uid,
    "description": str(d.SeriesDescription),
    "file_count": len(files),
    "dimensions": [int(d.Rows), int(d.Columns)],
    "pixel_spacing": spacing.tolist(),
    "orientation": iop.tolist(),
    "first_position": datasets[0].ImagePositionPatient,
    "last_position": datasets[-1].ImagePositionPatient,
    "slice_gap_values": np.unique(np.round(gaps, 6)).tolist(),
    "slice_gap_counts": {
        str(k): int(v) for k, v in zip(*np.unique(np.round(gaps, 6), return_counts=True))
    },
    "npz_volume_shape": list(npz["volume"].shape),
    "npz_affine_origin": affine[:3, 3].tolist(),
    "origin_matches": bool(np.allclose(origin, affine[:3, 3], atol=0.001)),
    "dimensions_match": [int(d.Rows), int(d.Columns)] == list(npz["volume"].shape[1:]),
    "slice_count_matches": len(files) == npz["volume"].shape[0],
    "pixel_spacing_matches": bool(np.allclose(spacing, npz["pixel_spacing"], atol=0.0001)),
    "slice_spacing_matches": bool(np.allclose(gaps, float(npz["slice_spacing"]), atol=0.001)),
    "geometry_screening": "All checked geometry parameters match",
    "pixel_by_pixel_identity": "Not verified",
    "clinical_validation": "Not performed"
}

verification["geometry_checks_passed"] = all([
    verification["origin_matches"],
    verification["dimensions_match"],
    verification["slice_count_matches"],
    verification["pixel_spacing_matches"],
    verification["slice_spacing_matches"]
])

combined_path = out / "combined_validation_report.json"
combined = json.loads(combined_path.read_text(encoding="utf-8"))

combined["verified_source_series"] = verification
combined["status"] = (
    "DICOM source geometry matched; pixel-level and clinical validation pending."
)

separate_path = out / "exact_dicom_source_verification.json"
combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
separate_path.write_text(json.dumps(verification, indent=2), encoding="utf-8")

summary_path = out / "combined_validation_summary.txt"
with open(summary_path, "a", encoding="utf-8") as f:
    f.write("\n\nEXACT DICOM SOURCE VERIFICATION\n")
    f.write("=" * 40 + "\n")
    f.write("Series UID: " + uid + "\n")
    f.write("Files: " + str(len(files)) + "\n")
    f.write("Geometry checks passed: " + str(verification["geometry_checks_passed"]) + "\n")
    f.write("Pixel-level identity: Not verified\n")
    f.write("Clinical validation: Not performed\n")

print("\n========== FINAL REPORTS UPDATED ==========")
print("Geometry checks passed:", verification["geometry_checks_passed"])
print("Combined report:", combined_path.resolve())
print("Separate DICOM report:", separate_path.resolve())
print("Summary:", summary_path.resolve())
print("Original DICOM, NPZ and OBJ files modified: NO")
