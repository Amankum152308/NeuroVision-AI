# NeuroVision AI

NeuroVision AI is an educational research prototype for vestibular schwannoma MRI review, dataset preparation, segmentation experiments and report generation. **It is not a clinical diagnostic system and must not be used to guide diagnosis or treatment.**

See [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md) for phase status, validation gates, and remaining prerequisites.

## Current implementation status

- FastAPI stores scan history and inference records in local SQLite.
- Upload accepts `.dcm`, `.nii`, `.nii.gz` and `.zip` up to 512 MB. DICOM/NIfTI metadata is returned without patient names or identifiers. ZIP archives are validated and listed; their contents are not extracted automatically.
- MRI slice previews are available for individual DICOM images and 3D NIfTI files. NIfTI planes are reoriented to canonical orientation for display.
- Reports contain safe metadata and only include segmentation volume after actual inference with a saved mask.
- No trained checkpoint or downloaded imaging data is included. The dashboard shows no evaluation metrics until a real held-out test evaluation is saved.
- The optional MONAI/PyTorch pipeline trains a 2D U-Net from validated, same-folder NIfTI image-mask pairs. DICOM-SEG conversion and pairing require a separate validated conversion step.
- Three.js builds an interactive 3D surface only from a saved model-inference mask. Without a real mask, the visualization page shows an explicit placeholder.

## Requirements

- Windows 10/11
- Python 3.11
- Node.js LTS and npm for the React frontend
- For training/inference: compatible PyTorch and MONAI installation (see below)
- For full medical image utilities: dependencies in `backend/requirements.txt`

Node.js/npm were not available on PATH when this workspace was inspected. Install the official Node.js LTS release from [nodejs.org](https://nodejs.org/en/download), restart VS Code, then verify:

```powershell
node --version
npm --version
```

Do not delete or recreate an existing Python virtual environment to install Node.js.

## Run locally

From the project directory:

### Backend

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

If PowerShell blocks activation, use this in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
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

## API

- `GET /api/health`
- `GET /api/scans`
- `POST /api/upload` — multipart field `file`
- `GET /api/analyze/{scan_id}` — `POST` remains supported for compatibility
- `GET /api/scans/{scan_id}/slice?axis=axial&index=0`
- `GET /api/scans/{scan_id}/segmentation` — only after completed inference
- `GET /api/scans/{scan_id}/surface` — marching-cubes surface from a saved inference mask
- `GET /api/models/status`
- `GET /api/metrics` — empty until `backend/models/evaluation.json` is produced by real test evaluation
- `GET /api/reports/{scan_id}` — downloadable PDF

When there is no checkpoint, analysis returns: **“Model not trained yet — please prepare dataset and train the model.”** A checkpoint on disk is not considered a completed scan segmentation; the scan status changes only after inference and mask persistence succeed.

## TCIA dataset acquisition

The file `data/manifest/Vestibular-Schwannoma-SEG-Feb-2021-manifest.tcia` is a TCIA download manifest, **not the MRI dataset**.

### Read-only DICOM metadata audit

After downloading DICOM data, audit all `.dcm` headers without loading pixel arrays or changing source files:

```powershell
py -3.11 backend\scripts\audit_dicom.py --input data\raw
```

The audit writes `data/dataset_audit.json` and `data/dataset_audit.txt`. It reports MRI, DICOM SEG, RT Structure Set, and other SOP classes; groups records by hashed patient/case plus study and series UIDs; checks segmentation/structure-set references to MRI series and instances; and omits patient names, IDs, and original filenames. The generated audit files are gitignored because they contain DICOM UIDs.

1. Install the official NBIA Data Retriever linked from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/nbia-retriever/).
2. Open the `.tcia` manifest in NBIA Data Retriever.
3. Download a small, manageable pilot subset first, following the collection's data-use terms.
4. Choose `data/raw/` (or a subfolder) for the downloaded files. Keep the originals unchanged and do not commit patient data.
5. From the project root, inventory the local download:

```powershell
py -3.11 backend\scripts\prepare_dataset.py --input data\raw
```

The script writes `data/processed/dataset_summary.json`. If no download is present, it reports that state and prints the next steps. Subject keys in summaries are one-way hashes; no patient identifiers are emitted. Only unambiguous same-folder NIfTI image/mask names are paired. DICOM series and DICOM-SEG objects are inventoried, but DICOM-SEG conversion and pairing are intentionally not guessed.

Review the summary, image-mask orientation, affine, dimensions, and spacing manually before training. The generated deterministic patient-level split groups all files by subject; individual slices are never split independently. Fewer than three paired subjects are kept in the training split, and training refuses to proceed without patient-level validation and test cohorts.

## Train and evaluate

The base backend environment intentionally does not install large ML packages. Install the optional requirements only in the existing backend environment when ready:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ml.txt
cd ..
```

Prepare data first, then train:

```powershell
py -3.11 backend\scripts\train_model.py --summary data\processed\dataset_summary.json --dataset-root data\raw --epochs 50
```

Training saves the best validation checkpoint and epoch log under `backend/models/`. Evaluate once on the held-out patient test split:

```powershell
py -3.11 backend\scripts\evaluate_model.py --summary data\processed\dataset_summary.json --dataset-root data\raw
```

Only this evaluation script writes `backend/models/evaluation.json`, which the dashboard uses for actual test Dice, IoU and HD95 where calculable. Keep checkpoints and evaluation artifacts local; they are gitignored.

Inference currently supports a **3D NIfTI scan** and the saved NeuroVision MONAI checkpoint. DICOM uploads are viewable as individual images, but DICOM-series inference is not yet implemented. Use the AI Segmentation page after training to run NIfTI inference. Surface reconstruction requires the optional scikit-image package from `requirements-ml.txt`.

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
.\backend\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```

After Node.js is installed:

```powershell
cd frontend
npm run build
```
