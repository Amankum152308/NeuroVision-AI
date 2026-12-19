# NeuroVision-AI: 3D Reconstruction and Validation

## 1. Project Overview

NeuroVision-AI is a medical imaging project focused on 3D reconstruction from MRI data and technical validation of reconstructed surface meshes.

The reconstruction workflow uses DICOM imaging data, a volumetric mask, physical coordinate mapping, and 3D surface extraction.

## 2. Dataset and Source Verification

The selected MRI series was verified against the reconstructed NPZ volume.

- Modality: MR
- Image dimensions: 384 x 384
- Number of slices: 80
- Pixel spacing: 0.546875 mm
- Slice spacing: 1.5 mm
- Volume shape: 80 x 384 x 384
- Pixel identity: Exact match verified

## 3. Reconstruction Details

The project contains two mesh versions:

### Original Mesh
- Vertices: 3,546
- Faces: 3,546
- Connected components: 1
- Boundary edges: 0
- Non-manifold edges: 2

### Experimental Mesh
- Reconstruction method: VTK Discrete Flying Edges
- Vertices: 3,546
- Faces: 7,088
- Connected components: 1
- Boundary edges: 0
- Non-manifold edges: 0
- Topology validation: Passed

## 4. Geometric Validation

The experimental mesh was compared with the original volumetric mask boundary.

### Mesh to Mask Boundary
- Mean distance: 0.5522 mm
- Median distance: 0.7500 mm
- 95th percentile: 0.7500 mm
- Maximum distance: 0.7500 mm
- Points within 1 mm: 100%

### Mask Boundary to Mesh
- Mean distance: 0.5062 mm
- Median distance: 0.6114 mm
- 95th percentile: 0.7500 mm
- Maximum distance: 0.7500 mm
- Points within 1 mm: 100%

## 5. Mesh-to-Mesh Comparison

Both mesh surfaces were compared using sampled vertices and face centres with VTK implicit surface distance calculations.

| Metric | Original to Experimental | Experimental to Original |
|---|---:|---:|
| Mean distance | 0.0833 mm | 0.0387 mm |
| Median distance | ~0 mm | ~0 mm |
| 95th percentile | 0.3745 mm | 0.1823 mm |
| Maximum distance | 0.3745 mm | 0.1823 mm |
| Within 1 mm | 100% | 100% |

These measurements indicate strong sampled geometric agreement. They are not exact Hausdorff distances.

## 6. Technologies Used

- Python 3.11
- NumPy
- pydicom
- VTK 9.6.2
- 3D Slicer 5.12.4
- DICOM
- NPZ
- OBJ
- JSON

## 7. Validation Reports

The `data/3d_reconstruction/` directory contains:

- `combined_validation_report.json`
- `exact_dicom_source_verification.json`
- `pixel_and_mesh_validation_report.json`
- `mesh_report.json`
- `experimental_mesh_validation_report.json`
- `mesh_mask_geometric_validation.json`
- `mesh_to_mesh_surface_comparison.json`
- `final_validation_report.json`
- `final_validation_report.txt`

## 8. Visual Inspection

The original and experimental meshes were opened in 3D Slicer.

Informal visual inspection reported a smooth appearance and similar overall shape.

Independent anatomical expert review remains pending.

## 9. Limitations

- Nearest-point and sampled surface distances are approximations.
- Exact Hausdorff distance has not been calculated.
- Visual similarity does not establish anatomical correctness.
- Independent clinical validation has not been performed.
- The results should not be used for diagnosis or treatment decisions.

## 10. Future Scope

- Exact surface-to-surface distance analysis.
- Independent anatomical expert review.
- Clinical validation using appropriately approved datasets.
- Automated reconstruction quality assessment.
- Improved visualization and reporting interface.

## 11. Data Integrity

Original DICOM files, NPZ volume data, and original OBJ mesh were preserved during the validation workflow.

---

**Project:** NeuroVision-AI  
**Module:** MRI 3D Reconstruction and Technical Validation  
**Status:** Technical prototype validation completed; independent clinical validation pending.
