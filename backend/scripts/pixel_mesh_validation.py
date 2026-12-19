import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pydicom

BASE = Path("../data")
OUT = BASE / "3d_reconstruction"
import os
UID = os.environ.get("DICOM_SERIES_UID")
if not UID:
    raise RuntimeError("Set DICOM_SERIES_UID environment variable before running this script.")

report = {
    "pixel_comparison": {},
    "mesh_topology": {},
    "limitations": [
        "Pixel similarity does not establish anatomical or clinical correctness.",
        "Independent clinical review has not been performed."
    ]
}

# 1. DICOM vs NPZ pixel comparison
print("\n========== 1. PIXEL COMPARISON ==========")

npz = np.load(BASE / "exploratory_tv_reconstruction.npz")
volume = np.asarray(npz["volume"], dtype=np.float64)

files = []
for f in BASE.rglob("*.dcm"):
    try:
        d = pydicom.dcmread(f)
        if str(d.SeriesInstanceUID) == UID:
            files.append((f, d))
    except Exception:
        pass

def projection(item):
    d = item[1]
    iop = np.asarray(d.ImageOrientationPatient, dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    return float(np.dot(np.asarray(d.ImagePositionPatient, dtype=float), normal))

files.sort(key=projection)

try:
    dicom_raw = np.stack([
        np.asarray(d.pixel_array, dtype=np.float64)
        for _, d in files
    ])

    print("DICOM stack:", dicom_raw.shape)
    print("NPZ volume:", volume.shape)

    if dicom_raw.shape != volume.shape:
        raise ValueError("DICOM and NPZ array shapes differ.")

    def compare(a, b):
        diff = a - b
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        exact = float(np.mean(a == b))

        if np.std(a) > 0 and np.std(b) > 0:
            corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        else:
            corr = None

        return {
            "mae": mae,
            "rmse": rmse,
            "exact_pixel_fraction": exact,
            "correlation": corr
        }

    candidates = []
    for rescale in [False, True]:
        stack = dicom_raw.copy()

        if rescale:
            stack = np.stack([
                dicom_raw[i] * float(getattr(d, "RescaleSlope", 1))
                + float(getattr(d, "RescaleIntercept", 0))
                for i, (_, d) in enumerate(files)
            ])

        for reverse_slices in [False, True]:
            for transpose in [False, True]:
                for flip_y in [False, True]:
                    for flip_x in [False, True]:
                        a = stack.copy()

                        if reverse_slices:
                            a = a[::-1]
                        if transpose:
                            a = a.transpose(0, 2, 1)
                        if flip_y:
                            a = np.flip(a, axis=1)
                        if flip_x:
                            a = np.flip(a, axis=2)

                        metrics = compare(a, volume)
                        candidates.append({
                            "rescale_applied": rescale,
                            "reverse_slices": reverse_slices,
                            "transpose": transpose,
                            "flip_y": flip_y,
                            "flip_x": flip_x,
                            **metrics
                        })

    candidates.sort(key=lambda x: x["mae"])
    best = candidates[0]

    report["pixel_comparison"] = {
        "dicom_files": len(files),
        "dicom_shape": list(dicom_raw.shape),
        "npz_shape": list(volume.shape),
        "dicom_dtype": str(dicom_raw.dtype),
        "npz_dtype": str(npz["volume"].dtype),
        "dicom_min_max": [float(dicom_raw.min()), float(dicom_raw.max())],
        "npz_min_max": [float(volume.min()), float(volume.max())],
        "direct_comparison": compare(dicom_raw, volume),
        "best_alignment_test": best,
        "exact_pixel_identity_confirmed": bool(best["exact_pixel_fraction"] == 1.0 and best["mae"] == 0.0),
        "interpretation": "Exact pixel match found" if best["exact_pixel_fraction"] == 1.0 and best["mae"] == 0.0 else "Exact pixel identity not established"
    }

    print("Direct MAE:", report["pixel_comparison"]["direct_comparison"]["mae"])
    print("Best MAE:", best["mae"])
    print("Best correlation:", best["correlation"])
    print("Exact pixel fraction:", best["exact_pixel_fraction"])
    print("Exact pixel identity:", report["pixel_comparison"]["exact_pixel_identity_confirmed"])

except Exception as e:
    report["pixel_comparison"] = {
        "status": "Comparison could not be completed",
        "error": str(e)
    }
    print("PIXEL CHECK ERROR:", e)

# 2. OBJ mesh topology using pure Python
print("\n========== 2. MESH TOPOLOGY ==========")

def inspect_obj(path):
    vertices = []
    faces = []
    edge_count = defaultdict(int)
    parent = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue

            if parts[0] == "v" and len(parts) >= 4:
                vertices.append([float(x) for x in parts[1:4]])

            elif parts[0] == "f" and len(parts) >= 4:
                ids = [int(x.split("/")[0]) for x in parts[1:]]
                ids = [x - 1 if x > 0 else len(vertices) + x for x in ids]
                faces.append(ids)

    n = len(vertices)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for face in faces:
        for i in range(len(face)):
            a = face[i]
            b = face[(i + 1) % len(face)]

            if not (0 <= a < n and 0 <= b < n):
                raise ValueError("Invalid OBJ vertex index")

            edge = tuple(sorted((a, b)))
            edge_count[edge] += 1
            union(a, b)

    boundary = sum(1 for x in edge_count.values() if x == 1)
    nonmanifold = sum(1 for x in edge_count.values() if x > 2)
    components = len({find(i) for i in range(n)}) if n else 0

    coords = np.asarray(vertices, dtype=float)

    return {
        "file": path.name,
        "vertices": n,
        "faces": len(faces),
        "unique_edges": len(edge_count),
        "boundary_edges": boundary,
        "nonmanifold_edges": nonmanifold,
        "connected_components": components,
        "bounds": [
            coords.min(axis=0).tolist(),
            coords.max(axis=0).tolist()
        ] if n else None,
        "topology_checks_passed": bool(
            boundary == 0 and nonmanifold == 0 and components == 1
        )
    }

for name in [
    "tv_surface_patient_coordinates.obj",
    "tv_surface_marching_cubes_experimental.obj"
]:
    path = OUT / name
    if path.exists():
        try:
            result = inspect_obj(path)
            report["mesh_topology"][name] = result
            print("\n", name)
            print("Vertices:", result["vertices"])
            print("Faces:", result["faces"])
            print("Boundary edges:", result["boundary_edges"])
            print("Non-manifold edges:", result["nonmanifold_edges"])
            print("Components:", result["connected_components"])
            print("Topology passed:", result["topology_checks_passed"])
        except Exception as e:
            report["mesh_topology"][name] = {"error": str(e)}
            print("MESH ERROR:", name, e)
    else:
        report["mesh_topology"][name] = {"error": "File not found"}

# 3. Save new reports
report_path = OUT / "pixel_and_mesh_validation_report.json"
summary_path = OUT / "pixel_and_mesh_validation_summary.txt"

report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

with open(summary_path, "w", encoding="utf-8") as f:
    f.write("NEUROVISION AI - PIXEL AND MESH VALIDATION\n")
    f.write("=" * 48 + "\n")
    f.write(json.dumps(report, indent=2))

print("\n========== COMPLETE ==========")
print("JSON:", report_path.resolve())
print("SUMMARY:", summary_path.resolve())
print("Original DICOM, NPZ and OBJ files modified: NO")
