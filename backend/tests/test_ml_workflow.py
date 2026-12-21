from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import (
    ExplicitVRLittleEndian,
    MRImageStorage,
    RTStructureSetStorage,
    generate_uid,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.data import load_nifti_pair
from app.ml.inference import run_nifti_inference
from app.ml.training import checkpoint_status, train_model
from app.services.rtstruct import convert_rtstruct_pairs


class NiftiPairTests(unittest.TestCase):
    def test_pair_loader_normalizes_and_preserves_binary_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            affine = np.diag([0.75, 0.75, 1.5, 1.0])
            image_data = np.arange(8 * 8 * 8, dtype=np.float32).reshape((8, 8, 8))
            label_data = np.zeros(image_data.shape, dtype=np.uint8)
            label_data[3:5, 3:5, 3:5] = 1
            image = nib.Nifti1Image(image_data, affine)
            image.header.set_xyzt_units("mm")
            label = nib.Nifti1Image(label_data, affine)
            label.header.set_xyzt_units("mm")
            nib.save(image, str(root / "image.nii.gz"))
            nib.save(label, str(root / "image_mask.nii.gz"))

            volume, mask, spacing = load_nifti_pair(root, "image.nii.gz", "image_mask.nii.gz")

        self.assertEqual(volume.shape, (8, 8, 8))
        self.assertTrue(np.isfinite(volume).all())
        self.assertEqual(set(np.unique(mask)), {0, 1})
        self.assertEqual(spacing, (0.75, 0.75, 1.5))

    def test_pair_loader_rejects_nonbinary_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            affine = np.diag([1.0, 1.0, 1.0, 1.0])
            image = nib.Nifti1Image(np.arange(512, dtype=np.float32).reshape((8, 8, 8)), affine)
            image.header.set_xyzt_units("mm")
            label = nib.Nifti1Image(np.full((8, 8, 8), 2, dtype=np.uint8), affine)
            label.header.set_xyzt_units("mm")
            nib.save(image, str(root / "image.nii.gz"))
            nib.save(label, str(root / "image_mask.nii.gz"))

            with self.assertRaisesRegex(ValueError, "labels must be 0 or 1"):
                load_nifti_pair(root, "image.nii.gz", "image_mask.nii.gz")


class RtstructPreparationTests(unittest.TestCase):
    def test_converter_builds_patient_private_aligned_nifti_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dicom"
            source.mkdir()
            study_uid = generate_uid()
            series_uid = generate_uid()
            patient_id = "local-test-patient"
            slice_uids = []
            source_hashes = []

            for index in range(3):
                sop_uid = generate_uid()
                slice_uids.append(sop_uid)
                path = source / f"slice_{index}.dcm"
                dataset = self._file_dataset(path, MRImageStorage, sop_uid)
                dataset.Modality = "MR"
                dataset.PatientID = patient_id
                dataset.StudyInstanceUID = study_uid
                dataset.SeriesInstanceUID = series_uid
                dataset.Rows = 8
                dataset.Columns = 8
                dataset.SamplesPerPixel = 1
                dataset.PhotometricInterpretation = "MONOCHROME2"
                dataset.BitsAllocated = 16
                dataset.BitsStored = 16
                dataset.HighBit = 15
                dataset.PixelRepresentation = 0
                dataset.PixelSpacing = [0.75, 0.75]
                dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
                dataset.ImagePositionPatient = [0, 0, index * 1.5]
                dataset.PixelData = np.full((8, 8), index + 10, dtype="<u2").tobytes()
                dataset.save_as(path, enforce_file_format=True)
                source_hashes.append(path.read_bytes())

            structure_path = source / "structure.dcm"
            structure = self._file_dataset(structure_path, RTStructureSetStorage, generate_uid())
            structure.Modality = "RTSTRUCT"
            structure.PatientID = patient_id
            structure.StudyInstanceUID = study_uid
            structure.SeriesInstanceUID = generate_uid()
            roi_definition = Dataset()
            roi_definition.ROINumber = 1
            roi_definition.ROIName = "TV"
            structure.StructureSetROISequence = Sequence([roi_definition])
            roi_contour = Dataset()
            roi_contour.ReferencedROINumber = 1
            contour = Dataset()
            contour.ContourGeometricType = "CLOSED_PLANAR"
            contour.NumberOfContourPoints = 4
            contour.ContourData = [2, 2, 1.5, 5, 2, 1.5, 5, 5, 1.5, 2, 5, 1.5]
            image_reference = Dataset()
            image_reference.ReferencedSOPClassUID = str(MRImageStorage)
            image_reference.ReferencedSOPInstanceUID = slice_uids[1]
            contour.ContourImageSequence = Sequence([image_reference])
            roi_contour.ContourSequence = Sequence([contour])
            structure.ROIContourSequence = Sequence([roi_contour])
            structure.save_as(structure_path, enforce_file_format=True)

            result = convert_rtstruct_pairs(source, root / "prepared")
            image_path = next((root / "prepared").rglob("*_image.nii.gz"))
            mask_path = next((root / "prepared").rglob("*_mask.nii.gz"))
            image = nib.load(str(image_path))
            mask = nib.load(str(mask_path))

            self.assertEqual(result["converted_pairs"], 1)
            self.assertEqual(image.shape, (8, 8, 3))
            self.assertEqual(mask.shape, image.shape)
            self.assertEqual(mask.header.get_xyzt_units()[0], "mm")
            self.assertEqual(set(np.unique(np.asarray(mask.dataobj))), {0, 1})
            self.assertGreater(int(np.count_nonzero(mask.dataobj)), 0)
            self.assertTrue(np.allclose(image.affine, mask.affine, atol=1e-4))
            self.assertEqual([path.read_bytes() for path in sorted(source.glob("slice_*.dcm"))], source_hashes)

    @staticmethod
    def _file_dataset(path: Path, sop_class: str, sop_instance: str) -> FileDataset:
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = sop_class
        meta.MediaStorageSOPInstanceUID = sop_instance
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = generate_uid()
        dataset = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        dataset.SOPClassUID = sop_class
        dataset.SOPInstanceUID = sop_instance
        return dataset


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed.")
class ThreeDTrainingAndInferenceTests(unittest.TestCase):
    def test_smoke_training_checkpoint_and_nifti_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_root = root / "training_data"
            for subject in ("subject-a", "subject-b", "subject-c"):
                subject_root = dataset_root / subject
                subject_root.mkdir(parents=True)
                image_data = np.arange(16 ** 3, dtype=np.float32).reshape((16, 16, 16))
                label_data = np.zeros((16, 16, 16), dtype=np.uint8)
                label_data[6:10, 6:10, 6:10] = 1
                affine = np.diag([1.0, 1.0, 1.5, 1.0])
                image = nib.Nifti1Image(image_data, affine)
                image.header.set_xyzt_units("mm")
                label = nib.Nifti1Image(label_data, affine)
                label.header.set_xyzt_units("mm")
                nib.save(image, str(subject_root / "case_image.nii.gz"))
                nib.save(label, str(subject_root / "case_mask.nii.gz"))

            output_dir = root / "models"
            import torch

            if not torch.cuda.is_available():
                with self.assertRaisesRegex(RuntimeError, "CUDA was requested"):
                    train_model(
                        dataset_root,
                        output_dir,
                        epochs=1,
                        batch_size=1,
                        patch_size=(8, 8, 8),
                        base_channels=2,
                        device_preference="cuda",
                    )

            result = train_model(
                dataset_root,
                output_dir,
                epochs=1,
                batch_size=1,
                learning_rate=1e-3,
                patch_size=(8, 8, 8),
                base_channels=2,
            )
            checkpoint = output_dir / "best_model.pt"
            self.assertEqual(result["status"], "completed")
            self.assertTrue(checkpoint_status(checkpoint)["model_ready"])
            self.assertTrue((output_dir / "latest_model.pt").is_file())
            self.assertTrue((output_dir / "training_history.json").is_file())

            input_path = dataset_root / "subject-a" / "case_image.nii.gz"
            output_path = root / "prediction.nii.gz"
            inference = run_nifti_inference(input_path, checkpoint, output_path)
            mask = nib.load(str(output_path))
            mask_data = np.asarray(mask.dataobj)
            self.assertEqual(inference["segmentation_status"], "completed")
            self.assertEqual(mask_data.shape, (16, 16, 16))
            self.assertEqual(mask_data.dtype, np.uint8)
            self.assertTrue(set(np.unique(mask_data)).issubset({0, 1}))
            self.assertTrue(np.allclose(mask.affine, nib.load(str(input_path)).affine, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
