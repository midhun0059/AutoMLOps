# AutoMLOps

**AutoMLOps** is a secure, web-based, multi-user platform for generic Machine Learning model lifecycle management — from dataset ingestion, exploration, preprocessing, automatic task detection, and multi-algorithm training across 23 algorithms to experiment tracking, model comparison, versioned registry, authenticated deployment serving, latency & drift monitoring, and threshold-driven automatic retraining.

---

## Implemented Modules (All 17)

1. **User Authentication** — Registration, login, JWT Bearer authentication, `bcrypt` password hashing, profile lookup (`/api/auth/me`), password change, and logout.
2. **Professional Dashboard** — Live KPIs, algorithm performance bar chart, task distribution pie chart, prediction latency & drift trend line chart, and recent experiments feed.
3. **Multi-user Project Management** — Isolated per-user ML projects with search, status filtering (`active`/`archived`), pagination, and cascading resource summaries.
4. **Dataset Upload and Management** — Multipart CSV/TSV/JSON upload with schema/size validation, sample dataset generator (`classification`, `regression`, `clustering`), row preview, and portable storage under `datasets/`.
5. **Data Exploration** — Per-column statistics (mean, std, min, quartiles, max, IQR outliers, unique/null counts, histograms, categorical top values), numeric correlation matrix, duplicate counts, and target distribution.
6. **Data Preprocessing** — Interactive preprocessing pipeline (missing value imputation, duplicate removal, categorical label/one-hot encoding, Standard/MinMax/Robust scaling, IQR outlier clipping, column dropping) producing versioned preprocessed datasets.
7. **Automatic ML Task Detection** — Heuristic inference of `classification` (binary/multiclass), `regression`, `clustering`, or `dimensionality_reduction` from target semantics and dataset shape, with manual override support.
8. **Algorithm Recommendation** — Dataset-aware ranked recommendations with fit scores, rationales, engine tags, and default hyperparameters.
9. **Machine Learning Training** — Single-algorithm and sequential multi-algorithm batch training (`POST /api/ml/train-batch`), configurable hyperparameters, preprocessing, train/test split, random seed reproducibility, and `.joblib` bundle persistence in `model_storage/`.
10. **Model Evaluation** — Task-specific metrics and visual diagnostics:
    - Classification: Accuracy, Macro Precision/Recall, Macro/Weighted F1, ROC-AUC, Confusion Matrix, per-class classification report, Feature Importances.
    - Regression: R², Adjusted R², RMSE, MSE, MAE, MAPE, Actual vs Predicted scatter data, Feature Importances.
    - Clustering: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score, Inertia (K-Means), Cluster Sizes, 2D PCA projection.
    - Dimensionality Reduction: Cumulative & per-component Explained Variance Ratio, Reconstruction MSE, 2D projection.
    - Feature Selection: ANOVA F / Pearson F scores, p-values, selected feature subset.
11. **Model Comparison** — Side-by-side multi-experiment comparison table, grouped Recharts bar chart, best-experiment highlighting, and direct model registration.
12. **Experiment Tracking** — Searchable, filterable, paginated run history with reproducible one-click re-runs (`/api/experiments/{id}/rerun`).
13. **Model Registry** — Project-scoped registered models with tags, descriptions, task metadata, and production/staging pointers.
14. **Model Versioning** — Immutable auto-incrementing versions (`v1`, `v2`, ...) with SHA-256 artifact checksums, stage transitions (`None`, `Staging`, `Production`, `Archived`), and isolated artifact copies.
15. **Model Deployment** — Authenticated serving endpoints (`/api/deployments/{id}/predict` and `/predict-batch`), lifecycle controls (`active`, `paused`, `stopped`), version swapping, and an interactive Live Inference Tester UI.
16. **Model Monitoring** — Persistent `PredictionLog` history, latency percentiles (`avg`, `p50`, `p95`, `max` vs SLA), error rate tracking, and statistical Data Drift monitoring (Population Stability Index + Z-score mean shift + unseen category rate).
17. **Automatic Retraining** — Configurable threshold policies (`drift_threshold`, `latency_threshold_ms`, `error_rate_threshold`, `min_predictions`, `max_model_age_days`, `auto_approve`, `auto_promote`), automatic & manual evaluation, approval/rejection queue, automated retraining execution, and Production promotion with live deployment hot-swapping.

---

## All 23 Supported Algorithms

- **Classification (8):** Logistic Regression, Decision Tree Classifier, Random Forest Classifier, SVM, KNN, Naive Bayes, Gradient Boosting Classifier, XGBoost Classifier
- **Regression (8):** Linear Regression, Decision Tree Regressor, Random Forest Regressor, SVR, Ridge, Lasso, Gradient Boosting Regressor, XGBoost Regressor
- **Clustering (4):** K-Means, DBSCAN, Agglomerative Clustering, Mean Shift
- **Dimensionality Reduction (2):** PCA, Truncated SVD
- **Feature Selection (1):** SelectKBest

### Platform Compatibility & Portable ML Backend

AutoMLOps automatically detects whether `scikit-learn` and `xgboost` are installed:
- **Standard Linux / Windows 11 (`requirements-full-ml.txt`):** Uses native `scikit-learn` and `xgboost` when installed.
- **Android Termux ARM64 (Python 3.14):** `scikit-learn`, `xgboost`, and `pydantic-core` (Pydantic v2 Rust extension) do not provide prebuilt Android ARM64 wheels on PyPI. AutoMLOps therefore pins `fastapi==0.99.1` + `pydantic==1.10.27` (pure Python), uses Termux `python-bcrypt` + `numpy` + `scipy` + `pandas`, and automatically routes all 23 algorithms through verified portable `NumPy`/`SciPy` implementations (`portable_numpy_scipy`).

---

## Project Structure

```
AutoMLOps/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers (auth, dashboard, projects, datasets, ml, experiments, registry, deployments, retraining)
│   │   ├── core/           # Portable pathlib config & JWT/bcrypt security
│   │   ├── database/       # SQLite WAL engine, session & safe schema initialization/migrations
│   │   ├── ml_engine/      # Preprocessor, task detector, recommender, 23 algorithms, evaluator, trainer
│   │   ├── models/         # SQLAlchemy ORM models & Pydantic schemas
│   │   ├── services/       # Dataset, registry, deployment/drift, retraining services
│   │   └── main.py
│   ├── tests/              # Pytest unit, algorithm, isolation, and E2E suites
│   ├── pytest.ini
│   ├── requirements.txt
│   └── requirements-full-ml.txt
├── frontend/               # React 18 + Vite + Tailwind CSS + React Router + Axios + Recharts
├── datasets/               # Persistent uploaded & preprocessed datasets
├── model_storage/          # Persistent joblib model bundles & immutable registry versions
└── documentation/
    └── ARCHITECTURE.md
```

---

## Setup & Running Locally

### 1. Backend (Android Termux or Windows 11)

```bash
cd AutoMLOps/backend

# On Termux (install binary-backed Termux packages first):
pkg install -y python-numpy python-pandas python-scipy python-bcrypt
pip install -r requirements.txt

# On Windows 11 (optional full native scikit-learn + xgboost):
# pip install -r requirements-full-ml.txt

# Initialize SQLite database safely:
python -m app.database.init_db

# Start API server:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Frontend

```bash
cd AutoMLOps/frontend
npm install

# Development server (proxies /api -> http://127.0.0.1:8000):
npm run dev

# Production build (Windows 11 / standard Linux):
npm run build

# Production build on Android Termux (uses Termux esbuild binary):
pkg install -y esbuild
npm run build:termux
```

### 3. Running Tests

```bash
cd AutoMLOps/backend
pytest
```
