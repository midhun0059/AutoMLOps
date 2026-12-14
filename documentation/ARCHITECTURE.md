# AutoMLOps Architecture, Database Schema & API Reference

## 1. Architecture Overview

AutoMLOps uses a decoupled two-tier architecture:
- **Frontend SPA (`frontend/`)**: React 18, Vite 5, Tailwind CSS 3, React Router 6, Axios (JWT Bearer interceptor), and Recharts.
- **Backend API (`backend/`)**: FastAPI (`0.99.1`), Pydantic (`1.10.27`), SQLAlchemy (`2.1.10`), SQLite with `PRAGMA foreign_keys=ON` and `WAL` journal mode, `bcrypt`, `PyJWT`, `joblib`, `numpy`, `pandas`, `scipy`, and optional `scikit-learn` / `xgboost`.
- **Portable Storage**: `backend/app/core/config.py` resolves `PROJECT_ROOT`, `DATASETS_DIR`, `MODEL_STORAGE_DIR`, and `DB_PATH` with `pathlib.Path` and POSIX-normalized relative storage paths in SQLite so database records work across Android Termux and Windows 11.

## 2. SQLite Database Schema (`10` Tables)

| Table | Purpose | Key Ownership / FK Links |
|---|---|---|
| `users` | Multi-user accounts & `bcrypt` hashes | PK `id`, unique `username`, `email` |
| `projects` | Isolated ML workspaces | `owner_id -> users.id` |
| `datasets` | Uploaded & preprocessed dataset metadata | `owner_id`, `project_id -> projects.id`, `parent_dataset_id` |
| `experiments` | Training config, metrics JSON, eval details, artifact path | `owner_id`, `project_id`, `dataset_id` |
| `registered_models` | Logical model entries per project | `owner_id`, `project_id`, unique `(owner_id, project_id, name)` |
| `model_versions` | Immutable versioned snapshots (`v1`, `v2`...) & SHA-256 | `registered_model_id`, `owner_id`, `experiment_id` |
| `deployments` | Serving endpoints, SLA/drift thresholds, rolling metrics | `owner_id`, `project_id`, `registered_model_id`, `model_version_id` |
| `prediction_logs` | Per-request inputs, outputs, probabilities, latency, drift | `deployment_id`, `model_version_id`, `owner_id` |
| `retraining_policies` | Drift/latency/error/age thresholds & auto-approve flags | `owner_id`, `project_id`, `registered_model_id`, `deployment_id` |
| `retraining_jobs` | Triggered retraining queue, approval state & promoted version | `owner_id`, `policy_id`, `source_version_id`, `new_version_id` |

## 3. API Endpoints (`/api`)

- **Health**: `GET /api/health`
- **Auth**: `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`, `POST /api/auth/change-password`, `POST /api/auth/logout`
- **Dashboard**: `GET /api/dashboard/summary`
- **Projects**: `GET /api/projects`, `POST /api/projects`, `GET /api/projects/{id}`, `PATCH /api/projects/{id}`, `DELETE /api/projects/{id}`
- **Datasets**: `GET /api/datasets`, `POST /api/datasets/upload`, `POST /api/datasets/sample`, `GET /api/datasets/{id}`, `GET /api/datasets/{id}/preview`, `GET /api/datasets/{id}/explore`, `POST /api/datasets/{id}/preprocess`, `DELETE /api/datasets/{id}`
- **ML & Training**: `GET /api/ml/algorithms`, `POST /api/ml/detect-task`, `POST /api/ml/recommend`, `POST /api/ml/train`, `POST /api/ml/train-batch`
- **Experiments**: `GET /api/experiments`, `POST /api/experiments/compare`, `GET /api/experiments/{id}`, `POST /api/experiments/{id}/rerun`, `DELETE /api/experiments/{id}`
- **Model Registry**: `GET /api/registry/models`, `POST /api/registry/models`, `GET /api/registry/models/{id}`, `DELETE /api/registry/models/{id}`, `POST /api/registry/versions/{id}/stage`
- **Deployments & Monitoring**: `GET /api/deployments`, `POST /api/deployments`, `GET /api/deployments/{id}`, `PATCH /api/deployments/{id}`, `DELETE /api/deployments/{id}`, `POST /api/deployments/{id}/predict`, `POST /api/deployments/{id}/predict-batch`, `GET /api/deployments/{id}/monitoring`, `GET /api/deployments/{id}/logs`
- **Retraining**: `GET /api/retraining/policies`, `POST /api/retraining/policies`, `PATCH /api/retraining/policies/{id}`, `DELETE /api/retraining/policies/{id}`, `POST /api/retraining/evaluate`, `GET /api/retraining/jobs`, `POST /api/retraining/trigger`, `POST /api/retraining/jobs/{id}/approve`, `POST /api/retraining/jobs/{id}/promote`, `POST /api/retraining/jobs/{id}/reject`

## 4. Android ARM64 Compatibility Notes

1. **`pydantic-core` (Pydantic v2)**: Requires `maturin`/Rust target `aarch64-unknown-linux-android` which `rustup` does not support on Termux; mitigated cleanly by pinning `fastapi==0.99.1` and `pydantic==1.10.27` (pure Python).
2. **`scikit-learn` & `xgboost`**: No prebuilt PyPI wheels for `aarch64-linux-android` Python 3.14; mitigated by implementing a dual-backend ML engine that uses native `scikit-learn`/`xgboost` where installed and falls back transparently to verified `NumPy`/`SciPy` implementations for all 23 algorithms.
3. **`esbuild` (Vite)**: `npm` install-scripts may be blocked and `@esbuild/android-arm64` version 0.21.5 does not match Termux's system `esbuild` 0.28.2; mitigated via `pkg install -y esbuild`, `"overrides": { "esbuild": "0.28.2" }`, `build.target: "es2022"`, and `npm run build:termux`.
