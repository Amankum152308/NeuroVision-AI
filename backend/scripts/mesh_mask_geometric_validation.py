import json
from pathlib import Path
import numpy as np

BASE = Path("../data")
OUT = BASE / "3d_reconstruction"

NPZ_PATH = BASE / "exploratory_tv_reconstruction.npz"
MESH_PATH = OUT / "tv_surface_marching_cubes_experimental.obj"

print("\n========== 1. LOAD ORIGINAL MASK ==========")

data = np.load(NPZ_PATH)
mask = np.asarray(data["mask"], dtype=bool)
affine = np.asarray(data["affine"], dtype=float)

print("Mask shape:", mask.shape)
print("Occupied voxels:", int(mask.sum()))

# Identify occupied boundary voxels using 6-neighbour connectivity
padded = np.pad(mask, 1, mode="constant", constant_values=False)

interior = (
    padded[1:-1, 1:-1, 1:-1]
    & padded[:-2, 1:-1, 1:-1]
    & padded[2:, 1:-1, 1:-1]
    & padded[1:-1, :-2, 1:-1]
    & padded[1:-1, 2:, 1:-1]
    & padded[1:-1, 1:-1, :-2]
    & padded[1:-1, 1:-1, 2:]
)

boundary = mask & ~interior
boundary_ijk = np.argwhere(boundary)

print("Boundary voxels:", len(boundary_ijk))

print("\n========== 2. LOAD EXPERIMENTAL MESH ==========")

vertices = []

with open(MESH_PATH, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        parts = line.split()
        if parts and parts[0] == "v" and len(parts) >= 4:
            vertices.append([float(x) for x in parts[1:4]])

vertices = np.asarray(vertices, dtype=float)

print("Mesh vertices:", len(vertices))

if len(vertices) == 0 or len(boundary_ijk) == 0:
    raise RuntimeError("Mesh or mask boundary is empty.")

# OBJ coordinates are LPS.
# Affine maps (x_index, y_index, z_index) to LPS.
# Mask array indexing is (slice, row, column).
inverse = np.linalg.inv(affine)

mesh_h = np.column_stack([vertices, np.ones(len(vertices))])
xyz = (inverse @ mesh_h.T).T[:, :3]
mesh_ijk = xyz[:, [2, 1, 0]]

# Convert both sets to physical millimetres.
# This also handles anisotropic voxel spacing.
mesh_mm = vertices
boundary_xyz = boundary_ijk[:, [2, 1, 0]]
boundary_h = np.column_stack([
    boundary_xyz, np.ones(len(boundary_xyz))
])
boundary_mm = (affine @ boundary_h.T).T[:, :3]

print("\n========== 3. GEOMETRIC DISTANCE ==========")

def nearest_distances(source, target, chunk=128):
    result = np.empty(len(source), dtype=float)

    for start in range(0, len(source), chunk):
        batch = source[start:start + chunk]
        delta = batch[:, None, :] - target[None, :, :]
        dist2 = np.sum(delta * delta, axis=2)
        result[start:start + len(batch)] = np.sqrt(
            np.min(dist2, axis=1)
        )

    return result

# Mesh vertices -> nearest mask boundary voxel centre
mesh_to_mask = nearest_distances(mesh_mm, boundary_mm)

# Mask boundary voxel centres -> nearest mesh vertex
mask_to_mesh = nearest_distances(boundary_mm, mesh_mm)

def stats(values):
    return {
        "mean_mm": float(np.mean(values)),
        "median_mm": float(np.median(values)),
        "p95_mm": float(np.percentile(values, 95)),
        "max_mm": float(np.max(values)),
        "within_1mm_percent": float(np.mean(values <= 1.0) * 100),
        "within_2mm_percent": float(np.mean(values <= 2.0) * 100)
    }

result = {
    "mesh_file": MESH_PATH.name,
    "mask_shape": list(mask.shape),
    "mesh_vertices": int(len(vertices)),
    "mask_boundary_voxels": int(len(boundary_ijk)),
    "mesh_to_mask_boundary": stats(mesh_to_mask),
    "mask_boundary_to_mesh": stats(mask_to_mesh),
    "mesh_vertex_voxel_bounds": [
        mesh_ijk.min(axis=0).tolist(),
        mesh_ijk.max(axis=0).tolist()
    ],
    "mask_bounds": [
        np.argwhere(mask).min(axis=0).tolist(),
        np.argwhere(mask).max(axis=0).tolist()
    ],
    "interpretation": "Geometric distance report only; not clinical validation."
}

report_path = OUT / "mesh_mask_geometric_validation.json"
summary_path = OUT / "mesh_mask_geometric_validation.txt"

report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

print("\nMESH TO MASK")
print(json.dumps(result["mesh_to_mask_boundary"], indent=2))

print("\nMASK TO MESH")
print(json.dumps(result["mask_boundary_to_mesh"], indent=2))

print("\n========== COMPLETE ==========")
print("JSON:", report_path.resolve())
print("SUMMARY:", summary_path.resolve())
print("Original DICOM, NPZ and OBJ modified: NO")
