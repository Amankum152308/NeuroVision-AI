from pathlib import Path
from collections import deque
import json
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
SOURCE = DATA / "exploratory_tv_reconstruction.npz"
OUT = DATA / "3d_reconstruction"
OUT.mkdir(parents=True, exist_ok=True)

loaded = np.load(SOURCE)
mask = loaded["mask"].astype(bool)
affine = loaded["affine"]

if not mask.any():
    raise RuntimeError("Mask is empty.")

# Count 26-connected components.
visited = np.zeros(mask.shape, dtype=bool)
components = []

for start in zip(*np.where(mask)):
    if visited[start]:
        continue

    queue = deque([start])
    visited[start] = True
    count = 0

    while queue:
        k, r, c = queue.popleft()
        count += 1

        for dk in (-1, 0, 1):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dk == dr == dc == 0:
                        continue

                    nk, nr, nc = k + dk, r + dr, c + dc

                    if (
                        0 <= nk < mask.shape[0]
                        and 0 <= nr < mask.shape[1]
                        and 0 <= nc < mask.shape[2]
                        and mask[nk, nr, nc]
                        and not visited[nk, nr, nc]
                    ):
                        visited[nk, nr, nc] = True
                        queue.append((nk, nr, nc))

    components.append(count)

# Six voxel faces, with outward winding in voxel coordinates.
faces = [
    ((0, 0, -1), [(0,0,0),(0,1,0),(1,1,0),(1,0,0)]),
    ((0, 0, 1),  [(0,0,1),(1,0,1),(1,1,1),(0,1,1)]),
    ((0, -1, 0), [(0,0,0),(1,0,0),(1,0,1),(0,0,1)]),
    ((0, 1, 0),  [(0,1,0),(0,1,1),(1,1,1),(1,1,0)]),
    ((-1, 0, 0), [(0,0,0),(0,0,1),(0,1,1),(0,1,0)]),
    ((1, 0, 0),  [(1,0,0),(1,1,0),(1,1,1),(1,0,1)])
]

vertices = {}
mesh_faces = []

def vertex_id(k, r, c):
    key = (k, r, c)

    if key not in vertices:
        voxel = np.array([c, r, k, 1.0])
        patient = affine @ voxel
        vertices[key] = len(vertices) + 1
        vertex_positions.append(patient[:3])

    return vertices[key]

vertex_positions = []

for k, r, c in zip(*np.where(mask)):
    for (dk, dr, dc), corners in faces:
        nk, nr, nc = k + dk, r + dr, c + dc

        if (
            0 <= nk < mask.shape[0]
            and 0 <= nr < mask.shape[1]
            and 0 <= nc < mask.shape[2]
            and mask[nk, nr, nc]
        ):
            continue

        # Convert voxel corner coordinates to voxel-boundary coordinates.
        ids = []
        for ck, cr, cc in corners:
            ids.append(
                vertex_id(
                    k + ck - 0.5,
                    r + cr - 0.5,
                    c + cc - 0.5
                )
            )

        mesh_faces.append(ids)

obj_path = OUT / "tv_surface_patient_coordinates.obj"

with obj_path.open("w", encoding="utf-8") as f:
    f.write("# Exploratory TV mask surface\n")
    f.write("# Coordinates transformed using MRI affine\n")

    for x, y, z in vertex_positions:
        f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")

    for face in mesh_faces:
        f.write("f " + " ".join(map(str, face)) + "\n")

slice_counts = mask.reshape(mask.shape[0], -1).sum(axis=1)
active_slices = np.where(slice_counts > 0)[0]

report = {
    "mesh_status": "created",
    "mask_voxels": int(mask.sum()),
    "connected_components_26": len(components),
    "component_voxel_counts": sorted(components, reverse=True),
    "mesh_vertices": len(vertex_positions),
    "mesh_faces": len(mesh_faces),
    "annotated_slice_count": int(len(active_slices)),
    "first_annotated_slice": int(active_slices.min()),
    "last_annotated_slice": int(active_slices.max()),
    "slice_spacing_mm": float(loaded["slice_spacing"]),
    "pixel_spacing_mm": loaded["pixel_spacing"].tolist(),
    "coordinate_system": "DICOM patient coordinates (LPS)",
    "clinical_validity_confirmed": False
}

(OUT / "mesh_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n3D SURFACE GENERATED")
for key, value in report.items():
    print(f"{key}: {value}")

print("\nOBJ file:", obj_path)
print("Report:", OUT / "mesh_report.json")
