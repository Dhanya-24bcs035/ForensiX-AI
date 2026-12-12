# ForensiX AI

Explainable deep-learning image forgery detection and localization: React + FastAPI + PyTorch + MongoDB.

## What is and is not included

| Part | Status |
|---|---|
| Dual-branch model (ResNet-50 RGB + noise-residual CNN + self-attention, classifier + mask decoder) | Implemented, unit-tested |
| Training, evaluation, ablation, robustness scripts | Implemented, smoke-tested on tiny synthetic data only |
| Grad-CAM | Implemented, tested |
| FastAPI backend (auth, upload validation, analysis, history, dashboard, PDF reports) | Implemented, 27 automated tests pass |
| React frontend (9 pages) | Implemented, production build verified |
| **Trained model weights** | **Not included. You must train it (see below).** |
| **Accuracy / IoU / ROC-AUC numbers** | **None exist yet.** The dashboard shows "no evaluation results" until you run evaluation. |
| Docker files | Written, not executed by the author |
| Optional extensions (AI-image detection, quantization, federated, video, metadata) | Not implemented, kept out of the main detector on purpose |

Without a checkpoint, `POST /api/analyze` returns **503** instead of fake predictions.
Object removal is **not** a predicted category (no reliable labels in CASIA/Columbia/NIST).

## 1. Prerequisites
Python 3.10-3.12, Node 20, MongoDB (local or Atlas). GPU optional.

## 2. Setup (Windows PowerShell)
```powershell
cd ForensiX-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch first (pick one)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ml.txt
Copy-Item .env.example .env        # then edit JWT_SECRET
python tests\test_env.py
python -m pytest -q                # expect all tests to pass
```

## 3. Data and training
See `docs/datasets.md`. Then:
```powershell
$env:PYTHONPATH = "."
python -m deep_learning.datasets.manifest --dataset casia2 --root deep_learning\datasets\raw\CASIA2 --out deep_learning\datasets\processed\casia2.csv
# CPU debugging run (small, fast, NOT meaningful results):
python -m deep_learning.training.train --manifest deep_learning\datasets\processed\casia2.csv --out deep_learning\checkpoints\debug --epochs 2 --img-size 128 --limit 60
# Real run (GPU or Colab recommended):
python -m deep_learning.training.train --manifest deep_learning\datasets\processed\casia2.csv --out deep_learning\checkpoints\main --epochs 30 --img-size 256 --batch-size 8
python -m deep_learning.evaluation.evaluate --checkpoint deep_learning\checkpoints\main\best.pt --manifest deep_learning\datasets\processed\casia2.csv --out deep_learning\checkpoints\main --robustness
# Ablation (trains 4 models):
python -m deep_learning.evaluation.run_ablation --manifest deep_learning\datasets\processed\casia2.csv --epochs 20 --robustness
```
Colab: upload the project and data, run the same commands with a GPU runtime, then download `deep_learning/checkpoints/main/` to your machine.

## 4. Run the app
```powershell
# terminal 1 (MongoDB running)
cd backend
uvicorn app.main:app --reload --port 8000     # docs: http://localhost:8000/docs
# terminal 2
cd frontend
npm install
npm run dev                                    # http://localhost:5173
```
Docker: `docker compose up --build` -> http://localhost:8080 (set `JWT_SECRET` in `.env`).

## 5. Security notes
Passwords hashed with bcrypt; JWT auth; uploads validated by extension, magic bytes, Pillow decode, size and pixel limits and never stored under user-chosen names; images are served only through authenticated, per-user endpoints; login attempts are rate-limited per process (use a gateway limiter when running several instances). Set a strong `JWT_SECRET` and serve over HTTPS in production.

## 6. Tests
`python -m pytest -q` covers noise residuals, all four model variants, Grad-CAM, leakage-safe splitting, mask/image augmentation alignment, and API behaviour (auth, validation, per-user isolation, reports, 503 without a model). API tests use an in-memory Mongo mock and a randomly initialised model solely to exercise the plumbing.

Predictions are probabilistic and are not legal proof.
