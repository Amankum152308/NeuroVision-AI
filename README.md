# NeuroVision AI

NeuroVision AI is an educational research prototype for vestibular schwannoma MRI review, dataset preparation, segmentation experiments and report generation. **It is not a clinical diagnostic system and must not be used to guide diagnosis or treatment.**

See [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md) for phase status, validation gates, and remaining prerequisites.

## Current implementation status

- FastAPI stores scan history and inference records in local SQLite.
- Upload accepts `.dcm`, `.nii`, `.nii.gz` and `.zip` up to 512 MB. DICOM/NIfTI metadata is returned without patient names or identifiers. ZIP archives are validated and listed; their contents are not extracted automatically.
- MRI slice previews are available for individual DICOM images and 3D NIfTI files. NIfTI planes are reoriented to canonical orientation for display.
- The segmentation pipeline uses a native PyTorch 3D U-Net. The local dataset workflow converts only `CLOSED_PLANAR` contours from a uniquely referenced `TV` RTSTRUCT ROI into binary NIfTI labels; source DICOM files are read-only.
- Dataset preparation and training run in a single background worker. Training requires separate patient groups in train, validation, and test splits; test metrics are only produced by the separate evaluation command.
- Reports contain safe metadata and only include segmentation volume after actual inference with a saved mask.
- No trained checkpoint or downloaded imaging data is included. The dashboard shows no evaluation metrics until a real held-out test evaluation is saved.
- The optional PyTorch pipeline trains a native 3D U-Net from geometry-validated MRI and binary-label NIfTI pairs. RTSTRUCT `TV` contours can be prepared from the local DICOM dataset.
- Three.js builds an interactive 3D surface only from a saved model-inference mask. Without a real mask, the visualization page shows an explicit placeholder.

## Requirements

- Windows 10/11
- Python 3.11
- Node.js LTS and npm for the React frontend
- For training/inference: compatible PyTorch installation (see below)
- For full medical image utilities: dependencies in `backend/requirements.txt`

Verify the installed tools with `node --version` and `npm --version`. Do not delete or recreate an existing Python virtual environment to install Node.js.

## Run locally

From the project directory. These commands use the workspace-level virtual environment one directory above this project:

### Backend

```powershell
..\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt -r backend\requirements-ml.txt
..\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Backend: <http://127.0.0.1:8000>  
API docs: <http://127.0.0.1:8000/docs>

### Frontend

Open another PowerShell terminal after installing Node.js:

```powershell
cd frontend
npm install
npm run dev
```

The Vite frontend defaults to <http://localhost:5173>. To use a different backend, set `VITE_API_URL` in the project-root `.env` (see `.env.example`).

## Dataset preparation and model training

The prepared training set is written to the ignored `data/processed/training_dataset/` directory. When the source contains DICOM, preparation pairs RTSTRUCT `TV` contours with the exact MRI series and SOP instances they reference, validates the series geometry, and writes anonymized NIfTI image/label pairs. It does not derive labels from MRI appearance. Paired NIfTI files with matching affine geometry and binary `{0, 1}` labels are also supported by the training scripts.

Install the optional ML dependencies in the Python environment used by the backend:

```powershell
..\.venv\Scripts\python.exe -m pip install -r backend\requirements-ml.txt
```

Prepare data from the project root:

```powershell
..\.venv\Scripts\python.exe backend\scripts\prepare_dataset.py --input data\raw
```

The same operation is available from **Model Performance → Prepare labeled dataset**. It reports rejected annotations and geometry mismatches; no source DICOM is edited. Review the saved patient splits and annotations before using them. The available RTSTRUCT labels are not independently confirmed clinical ground truth.

Start training from the project root:

```powershell
..\.venv\Scripts\python.exe backend\scripts\train_model.py --epochs 50 --batch-size 1 --learning-rate 0.001 --device auto
```

Training saves `backend/models/best_model.pt`, `latest_model.pt`, and JSON/CSV epoch history only after actual optimization. Select `auto`, `cpu`, or `cuda`; requesting unavailable CUDA fails explicitly. The UI can also start training and display live epoch/loss/validation-patch metrics. Validation patch scores are not held-out test metrics.

After training, evaluate the held-out patient groups separately:

```powershell
..\.venv\Scripts\python.exe backend\scripts\evaluate_model.py
```

Only this evaluation writes held-out full-volume Dice, IoU, and HD95 results for the performance dashboard. A synthetically generated MRI without a corresponding labeled volume is inference-only and must never be treated as a training example.

## API

- `GET /api/health`
- `GET /api/scans`
- `DELETE /api/scans/{scan_id}` — removes one scan record, its upload, and scan-prefixed generated artifacts
- `DELETE /api/scans/bulk` — accepts `{"scan_ids": ["<uuid>", ...]}` and returns per-scan deletion results (up to 100 IDs)
- `GET /api/dataset/status`
- `POST /api/dataset/prepare` — starts local DICOM RTSTRUCT-to-NIfTI preparation in the background
- `GET /api/training/status`
- `POST /api/training/start` — starts patient-split 3D U-Net training in the background
- `POST /api/upload` — multipart field `file`
- `GET /api/analyze/{scan_id}` — `POST` remains supported for compatibility
- `GET /api/scans/{scan_id}/slice?axis=axial&index=0`
- `GET /api/scans/{scan_id}/segmentation` — only after completed inference
- `GET /api/scans/{scan_id}/surface` — marching-cubes surface from a saved inference mask
- `GET /api/models/status`
- `GET /api/metrics` — empty until `backend/models/evaluation.json` is produced by real test evaluation
- `GET /api/reports/{scan_id}` — downloadable PDF

When there is no checkpoint, analysis returns: **“Model not trained yet — please prepare dataset and train the model.”** A checkpoint on disk is not considered a completed scan segmentation; the scan status changes only after inference and mask persistence succeed.

The **Manage Scans** page confirms individual or bulk deletion before making a request. Deletion is limited to the selected scan's UUID-named upload and UUID-prefixed files in `backend/predictions/`; artifacts referenced by another scan, symlinks, and files outside those locations are preserved. A scan with active inference cannot be deleted. Reports are generated in the response and 3D surfaces are generated on demand, so neither is currently persisted separately. Checkpoints, training histories, downloaded data, and prepared datasets are outside the deletion scope.

## TCIA dataset acquisition

The file `data/manifest/Vestibular-Schwannoma-SEG-Feb-2021-manifest.tcia` is a TCIA download manifest, **not the MRI dataset**.

### Read-only DICOM metadata audit

After downloading DICOM data, audit all `.dcm` headers without loading pixel arrays or changing source files:

```powershell
..\.venv\Scripts\python.exe backend\scripts\audit_dicom.py --input data\raw
```

The audit writes `data/dataset_audit.json` and `data/dataset_audit.txt`. It reports MRI, DICOM SEG, RT Structure Set, and other SOP classes; groups records by hashed patient/case plus study and series UIDs; checks segmentation/structure-set references to MRI series and instances; and omits patient names, IDs, and original filenames. The generated audit files are gitignored because they contain DICOM UIDs.

1. Install the official NBIA Data Retriever linked from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/nbia-retriever/).
2. Open the `.tcia` manifest in NBIA Data Retriever.
3. Download a small, manageable pilot subset first, following the collection's data-use terms.
4. Choose `data/raw/` (or a subfolder) for the downloaded files. Keep the originals unchanged and do not commit patient data.
5. From the project root, prepare the local download:

```powershell
..\.venv\Scripts\python.exe backend\scripts\prepare_dataset.py --input data\raw
```

The script writes referenced `TV` RTSTRUCT annotations as geometry-validated NIfTI image/label pairs under `data/processed/training_dataset/`, and saves `data/processed/dataset_summary.json`. It reads source DICOM files without modifying them, emits hashed subject keys, and rejects unsupported or ambiguous annotations. Use `--skip-rtstruct-conversion` for inventory-only behavior.

Review the summary, image-mask orientation, affine, dimensions, spacing, and annotations before training. Splits are deterministic and patient-level; training refuses to proceed without separate train, validation, and held-out test groups. DICOM-SEG conversion is not implemented.

Inference supports a **3D NIfTI scan** and a completed NeuroVision 3D U-Net checkpoint. DICOM uploads are viewable as individual images, but DICOM-series inference is not yet implemented. Use the AI Segmentation page after training to run NIfTI inference. Surface reconstruction requires the optional scikit-image package from `requirements-ml.txt`.

## Data and privacy

- SQLite history: `backend/neurovision.sqlite3`
- Uploaded files: `backend/uploads/`
- Inference masks: `backend/predictions/`
- Downloaded dataset: `data/raw/`
- Generated dataset summary: `data/processed/`
- Model checkpoints and logs: `backend/models/`

These paths are excluded from Git. Do not commit patient images, reports containing sensitive metadata, secrets, virtual environments, or model weights. API metadata intentionally omits DICOM patient/study identifiers and original client filenames.

## Tests

Run backend tests from the project root:

```powershell
..\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```

```powershell
cd frontend
npm run build
```
