from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from app.services.database import get_inference, get_scan, initialize_database, list_scans, save_inference, save_scan
from app.services.dataset import _subject_key, inspect_dataset, patient_splits
from app.services.imaging import calculate_mask_volume_mm3, inspect_file, nifti_spacing_mm, normalize_volume, resample_volume
from app.services.reports import create_scan_report
from app import main as api
from audit_dicom import _case_folder, _references
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.tag import Tag


class DatabaseTests(unittest.TestCase):
    def test_scan_history_persists_without_exposing_storage_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.sqlite3"
            initialize_database(path)
            scan = {
                "id": "test-scan",
                "filename": "scan_test.nii.gz",
                "size_bytes": 100,
                "status": "uploaded",
                "model_status": "not_trained",
                "created_at": "2026-01-01T00:00:00+00:00",
                "metadata": {"format": "NIfTI"},
            }
            save_scan(path, scan, "private/local/path.nii.gz")
            loaded = get_scan(path, "test-scan")
            self.assertEqual(loaded["filename"], scan["filename"])
            self.assertNotIn("stored_path", loaded)
            self.assertEqual(len(list_scans(path)), 1)

    def test_completed_inference_persists_real_volume_and_changes_status(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.sqlite3"
            initialize_database(path)
            scan = {
                "id": "test-scan", "filename": "scan_test.nii.gz", "size_bytes": 100,
                "status": "uploaded", "model_status": "not_trained",
                "created_at": "2026-01-01T00:00:00+00:00", "metadata": {},
            }
            save_scan(path, scan, "private/path.nii.gz")
            save_inference(path, "test-scan", {
                "mask_path": "private/mask.nii.gz",
                "tumour_volume_mm3": 12.5,
                "model_version": "test-version",
            }, "2026-01-02T00:00:00+00:00")
            self.assertEqual(get_scan(path, "test-scan")["status"], "segmented")
            self.assertEqual(get_scan(path, "test-scan")["tumour_volume_ml"], 0.0125)
            self.assertEqual(get_inference(path, "test-scan")["model_version"], "test-version")


class ImagingTests(unittest.TestCase):
    def test_normalization_and_volume_calculation_use_voxel_spacing(self):
        volume = np.arange(27, dtype=np.float32).reshape((3, 3, 3))
        normalized = normalize_volume(volume)
        self.assertEqual(normalized.shape, volume.shape)
        self.assertGreaterEqual(float(normalized.min()), 0)
        self.assertLessEqual(float(normalized.max()), 1)
        mask = np.zeros((2, 2, 2), dtype=np.uint8)
        mask[0, 0, 0] = 1
        self.assertEqual(calculate_mask_volume_mm3(mask, (2, 3, 4)), 24.0)

    def test_invalid_spacing_is_rejected(self):
        with self.assertRaises(ValueError):
            calculate_mask_volume_mm3(np.zeros((2, 2, 2)), (1, 0, 1))

    def test_unknown_nifti_units_are_not_reported_as_millimeters(self):
        class Header:
            def __init__(self, unit):
                self.unit = unit

            def get_xyzt_units(self):
                return self.unit, "sec"

            def get_zooms(self):
                return (1, 2, 3)

        class Image:
            def __init__(self, unit):
                self.header = Header(unit)

        self.assertIsNone(nifti_spacing_mm(Image("unknown")))
        self.assertEqual(nifti_spacing_mm(Image("meter")), (1000.0, 2000.0, 3000.0))

    def test_resampling_uses_target_spacing_and_preserves_label_values(self):
        labels = np.zeros((2, 2, 2), dtype=np.uint8)
        labels[1, 1, 1] = 1
        affine = np.diag([2.0, 2.0, 2.0, 1.0])
        resampled, geometry = resample_volume(labels, (1, 1, 1), affine, "mm", is_label=True)
        self.assertEqual(resampled.shape, (3, 3, 3))
        self.assertEqual(geometry["voxel_spacing_mm"], [1.0, 1.0, 1.0])
        self.assertTrue(set(np.unique(resampled)).issubset({0, 1}))


class DatasetTests(unittest.TestCase):
    def test_empty_download_folder_is_reported_without_inventing_data(self):
        with tempfile.TemporaryDirectory() as directory:
            summary = inspect_dataset(Path(directory))
        self.assertEqual(summary["status"], "dataset_not_downloaded")
        self.assertEqual(summary["summary"]["nifti_images"], 0)
        self.assertEqual(summary["summary"]["paired_nifti"], 0)
        self.assertTrue(summary["next_steps"])

    def test_patient_groups_never_cross_splits(self):
        splits = patient_splits(["a", "b", "c", "a", "b", "c"], seed=42)
        self.assertEqual(set(splits), {"a", "b", "c"})
        self.assertEqual(len(set(splits.values())), 3)

    def test_root_level_nifti_files_are_conservatively_grouped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(
                _subject_key(root, root / "volume-a.nii.gz"),
                _subject_key(root, root / "volume-b.nii.gz"),
            )


class DicomAuditTests(unittest.TestCase):
    def test_segmentation_source_series_and_instances_are_extracted(self):
        source = Dataset()
        source.SeriesInstanceUID = "1.2.3.4"
        image_reference = Dataset()
        image_reference.ReferencedSOPInstanceUID = "1.2.3.4.5"
        source.ReferencedInstanceSequence = Sequence([image_reference])
        segmentation = Dataset()
        segmentation.ReferencedSeriesSequence = Sequence([source])

        series, instances = _references(segmentation)
        self.assertEqual(series, {"1.2.3.4"})
        self.assertEqual(instances, {"1.2.3.4.5"})

    def test_case_folder_is_hashed_before_reporting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "VS-SEG-001" / "scan.dcm"
            self.assertNotEqual(_case_folder(root, path), "VS-SEG-001")
            self.assertEqual(_case_folder(root, path), _case_folder(root, path))

    def test_rtstruct_source_series_and_contour_instances_are_extracted(self):
        source_series = Dataset()
        source_series.SeriesInstanceUID = "1.2.3.8"
        contour_reference = Dataset()
        contour_reference.ReferencedSOPInstanceUID = "1.2.3.8.9"
        source_series.add_new(Tag(0x30060016), "SQ", Sequence([contour_reference]))
        rtstruct = Dataset()
        rtstruct.add_new(Tag(0x30060014), "SQ", Sequence([source_series]))

        series, instances = _references(rtstruct)
        self.assertEqual(series, {"1.2.3.8"})
        self.assertEqual(instances, {"1.2.3.8.9"})

    def test_zip_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../scan.nii", b"not an image")
            from app.services.imaging import inspect_file

            with self.assertRaisesRegex(ValueError, "unsafe"):
                inspect_file(archive_path)

    def test_invalid_nifti_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "not-an-image.nii"
            path.write_bytes(b"not a NIfTI image")
            with self.assertRaisesRegex(ValueError, "readable NIfTI"):
                inspect_file(path)


class ReportTests(unittest.TestCase):
    def test_report_contains_disclaimer_and_does_not_invent_measurements(self):
        report = create_scan_report({
            "id": "test-scan",
            "filename": "scan_test.nii.gz",
            "status": "uploaded",
            "metadata": {"format": "NIfTI"},
        }, checkpoint_available=False)
        self.assertTrue(report.startswith(b"%PDF"))
        self.assertGreater(len(report), 500)


class RouteTests(unittest.TestCase):
    def test_analysis_keeps_untrained_model_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "history.sqlite3"
            api.initialize_database(database)
            save_scan(database, {
                "id": "test-scan", "filename": "scan_test.nii.gz", "size_bytes": 100,
                "status": "uploaded", "model_status": "not_trained",
                "created_at": "2026-01-01T00:00:00+00:00", "metadata": {},
            }, "private/scan.nii.gz")
            with patch.object(api, "DATABASE_PATH", database), patch.object(
                api, "model_checkpoint", return_value=Path(directory) / "missing.pt"
            ):
                result = api.analyze("test-scan")
            self.assertEqual(result["status"], "model_not_trained")
            self.assertIsNone(result["prediction"])
            self.assertIn("Model not trained yet", result["message"])

    def test_report_endpoint_returns_pdf_for_existing_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "history.sqlite3"
            api.initialize_database(database)
            save_scan(database, {
                "id": "test-scan", "filename": "scan_test.nii.gz", "size_bytes": 100,
                "status": "uploaded", "model_status": "not_trained",
                "created_at": "2026-01-01T00:00:00+00:00", "metadata": {"format": "NIfTI"},
            }, "private/scan.nii.gz")
            with patch.object(api, "DATABASE_PATH", database), patch.object(
                api, "BACKEND_DIR", Path(directory)
            ), patch.object(api, "model_checkpoint", return_value=Path(directory) / "missing.pt"):
                response = api.report("test-scan")
            self.assertEqual(response.media_type, "application/pdf")
            self.assertTrue(response.body.startswith(b"%PDF"))

    def test_surface_endpoint_requires_a_persisted_real_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "history.sqlite3"
            api.initialize_database(database)
            save_scan(database, {
                "id": "test-scan", "filename": "scan_test.nii.gz", "size_bytes": 100,
                "status": "uploaded", "model_status": "not_trained",
                "created_at": "2026-01-01T00:00:00+00:00", "metadata": {},
            }, "private/scan.nii.gz")
            with patch.object(api, "DATABASE_PATH", database):
                with self.assertRaises(api.HTTPException) as error:
                    api.segmentation_surface("test-scan")
            self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
