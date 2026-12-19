# NeuroVision AI implementation plan and gates

This plan preserves the existing FastAPI, React and Vite project. All clinical-data and model-result gates are intentionally strict: no downloaded images, masks, training results or predictions are fabricated.

| Phase | Scope | Implementation status | Exit gate / remaining dependency |
|---|---|---|---|
| 1. Inspect and plan | Review existing files, API, dependencies, manifest, and runtime availability. | Complete. Existing dashboard and starter API were retained and expanded. | None. |
| 2. Backend and database | Persistent SQLite history; health, scans, upload, analyze, model-status, metrics and PDF-report APIs; CORS, validation, safe metadata and size limits. | Complete; startup and endpoint smoke tests pass. | Verify successful upload with a real, authorized MRI file after dataset acquisition. |
| 3. Frontend and API integration | Responsive dashboard and ten research workflows; real scan activity and model/evaluation states. | Implemented; existing dark navy/teal design preserved. | Install Node.js LTS and run `npm install` / `npm run build`; Node/npm are not installed on this computer. |
| 4. Medical image processing | DICOM/NIfTI metadata, orientation and spatial-unit checks, DICOM series loading, NIfTI slices, normalization, spacing-aware resampling, overlay and mask volume. | Complete for implemented services; unit tests pass. | Validate geometry against downloaded collection cases. |
| 5. Dataset preparation | Inventory DICOM/NIfTI, conservatively pair NIfTI masks, compare geometry, hash subject groups and create deterministic patient-level splits. | Complete; empty-folder run reports that the dataset is not downloaded. | Download data with NBIA Data Retriever; manually verify annotation semantics and patient grouping. DICOM-SEG conversion/pairing is not guessed. |
| 6. Model pipeline | Configurable MONAI 2D U-Net, Dice plus cross-entropy loss, checkpoint/log saving and held-out patient evaluation with Dice, IoU and HD95. | Code and CLI implemented; no training or metric output has been generated. | Install `backend/requirements-ml.txt`, acquire verified pairs, then train and evaluate. |
| 7. Inference and 3D | NIfTI checkpoint inference, saved mask and physical volume; Three.js marching-cubes surface from that mask. | Implemented and gated on a real checkpoint and inference mask. | Run real inference; install Node.js/Three.js and optional scikit-image dependencies. DICOM-series inference is not yet supported. |
| 8. Reports and validation | Safe PDF reports, focused backend tests, privacy ignores and setup/data/training instructions. | Complete; 15 backend tests pass and `pip check` is clean. | Run the frontend build after installing Node.js; perform dataset/model integration validation after acquisition and training. |

## Manual prerequisites and commands

1. Install the official Node.js LTS release from <https://nodejs.org/en/download>, restart VS Code, and verify `node --version` and `npm --version`.
2. Open `data/manifest/Vestibular-Schwannoma-SEG-Feb-2021-manifest.tcia` with the official NBIA Data Retriever and download a small, permitted subset into `data/raw/`.
3. Run dataset inventory from the project root:

   ```powershell
   py -3.11 backend\scripts\prepare_dataset.py --input data\raw
   ```

4. When verified image-mask pairs are available, install optional training packages in the existing backend environment, then train and evaluate:

   ```powershell
   Set-Location backend
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements-ml.txt
   Set-Location ..
   py -3.11 backend\scripts\train_model.py --summary data\processed\dataset_summary.json --dataset-root data\raw --epochs 50
   py -3.11 backend\scripts\evaluate_model.py --summary data\processed\dataset_summary.json --dataset-root data\raw
   ```

5. After Node.js installation, build and run the frontend:

   ```powershell
   Set-Location frontend
   npm install
   npm run build
   npm run dev
   ```
