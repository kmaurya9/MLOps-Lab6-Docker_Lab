# 🐳 Lab 6 – Docker Lab: Term Deposit Subscription Prediction

**Author:** Kshitij Maurya

An end-to-end machine learning pipeline that is fully containerized with Docker. One container trains the models and a second one serves predictions through a **FastAPI** REST API and a small web UI. **Docker Compose** wires them together with a shared volume.

The model predicts whether a bank client will **subscribe to a term deposit** after being contacted in a phone marketing campaign. It uses the **UCI Bank Marketing** dataset (`bank-additional-full.csv`, 41,188 clients).

## 🚀 Project Overview

- Trains **3 models** (Logistic Regression, Random Forest, Gradient Boosting) and automatically keeps the best one by **F1 score**
- Preprocessing pipeline: scaling for numeric columns, one-hot encoding for categorical columns, plus one engineered feature
- **FastAPI** service with single and batch prediction endpoints, health, version and metrics endpoints
- **Web UI** with a probability gauge and a table comparing the trained models
- Runs entirely in **Docker**, so no local Python setup is needed
- Unit tests (`pytest`) and a GitHub Actions workflow that runs the tests and builds both images

## 🧱 Architecture

```
data/bank_marketing.csv  (bind mount, read-only)
            │
   ┌────────▼─────────┐
   │ trainer container│  preprocess → train 3 models → pick best by F1
   └────────┬─────────┘
            │ writes model.pkl, preprocess.pkl, metrics.json
   ┌────────▼─────────┐
   │  model_store     │  named Docker volume shared by both services
   └────────┬─────────┘
            │ read-only
   ┌────────▼─────────┐
   │  api container   │  FastAPI on :8000  →  /predict, /predict/batch,
   └──────────────────┘                      /metrics, /health, /version, /ui
```

The `api` service only starts once the `trainer` has **exited successfully** (`depends_on: condition: service_completed_successfully`), so the API never starts without a model.

## 🧩 Docker Concepts Used

| Concept | Where it is used |
|---|---|
| Dockerfile / image | `training/Dockerfile.train`, `api/Dockerfile.api` |
| Layer caching | `requirements.txt` is copied and installed before the source code |
| Multi-container app | `docker-compose.yml` defines the `trainer` and `api` services |
| Shared named volume | `model_store`: the trainer writes the artifacts and the API reads them (`:ro`) |
| Bind mount | `./data` is mounted read-only into the trainer |
| Service ordering | `depends_on` with `service_completed_successfully` |
| Port mapping | `8000:8000` exposes the API on the host |
| Environment variables | `LOG_LEVEL` controls the API log level |
| Health check | `HEALTHCHECK` in `Dockerfile.api` calls `/health` |

## 📊 Dataset and Features

| Group | Columns |
|---|---|
| Client profile | `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` |
| This campaign | `contact`, `month`, `day_of_week`, `campaign` |
| Previous campaign | `pdays`, `previous`, `poutcome` |
| Economic indicators | `emp_var_rate`, `cons_price_idx`, `cons_conf_idx`, `euribor3m`, `nr_employed` |
| Target | `y` (`yes` / `no`), about 11% `yes` |

Preprocessing notes:
- Column names such as `emp.var.rate` are renamed to snake_case (`emp_var_rate`) so they work as JSON fields.
- `duration` (call length) is **dropped**. It is only known after the call has ended, so using it would leak the answer.
- Engineered feature `previously_contacted` = `1` if `pdays != 999` (999 means the client was never contacted before).
- Only ~11% of clients subscribe, so Logistic Regression and Random Forest use `class_weight="balanced"`, and models are compared by **F1** rather than accuracy.
- The preprocessor is fitted on the training split only.

## ✅ Prerequisites

- **Docker** with **Docker Compose** (Docker Desktop on macOS / Windows, or Docker Engine with the compose plugin on Linux), and Docker running
- Port **8000** free on your machine
- Python is **not** needed to run the lab. It is only needed to run the tests outside Docker (see below).

## ⚡ Quick Start

```bash
git clone <this-repo-url>
cd <repo-folder>
docker compose up --build
```

On older Docker installs that only have the standalone Compose v1, use `docker-compose up --build`. It needs version 1.29 or newer.

1. The `trainer` container trains the 3 models, prints their metrics and exits. This takes about 10 seconds.
2. The `api` container then starts on port 8000. The terminal keeps showing the API logs.

Then open:
- Web UI: <http://localhost:8000/ui/>
- Swagger docs: <http://localhost:8000/docs>

To check it from another terminal:

```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true}
```

Stop with `Ctrl+C`, then `docker compose down`. Add `-v` to also delete the trained model volume.

If port 8000 is already in use, change the left side of `"8000:8000"` in `docker-compose.yml` (e.g. `"8080:8000"`) and use that port in the URLs.

## 🔌 API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service info |
| GET | `/health` | Health check, including whether the model is loaded |
| GET | `/version` | API version, selected model and dataset size |
| GET | `/metrics` | Training metrics of all 3 models |
| POST | `/predict` | Predict for one client |
| POST | `/predict/batch` | Predict for up to 100 clients |
| GET | `/ui/` | Web interface |
| GET | `/docs` | Interactive Swagger docs |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
    "default": "no", "housing": "yes", "loan": "no",
    "contact": "cellular", "month": "may", "day_of_week": "thu", "campaign": 1,
    "pdays": 999, "previous": 0, "poutcome": "nonexistent",
    "emp_var_rate": -1.8, "cons_price_idx": 92.893, "cons_conf_idx": -46.2,
    "euribor3m": 1.299, "nr_employed": 5099.1
  }'
```

Response:

```json
{ "subscribe_probability": 0.3706, "likelihood": "Medium" }
```

`likelihood` is `Low` below 0.3, `Medium` from 0.3 to 0.6 and `High` from 0.6 up. Invalid categories or out-of-range values are rejected with `422`.

### Batch request

Send a JSON **list** of the same objects to `/predict/batch`. The response is `{"predictions": [...]}`, in the same order as the input.

## 📈 Results

The 80/20 stratified split gives these test-set results:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.835 | 0.368 | 0.646 | 0.468 | 0.801 |
| **Random Forest** ⭐ | 0.866 | 0.434 | 0.635 | **0.516** | 0.815 |
| Gradient Boosting | 0.902 | 0.673 | 0.246 | 0.360 | 0.811 |

Gradient Boosting has the highest accuracy but misses most subscribers (recall 0.25). That is why F1 is used to pick the model.

## 🔁 Retrain the Model

```bash
docker compose run --rm trainer   # writes new artifacts to the shared volume
docker compose restart api        # the API loads the artifacts at startup
```

## 🧪 Run Tests

Inside Docker, with no local Python setup (macOS / Linux):

```bash
docker run --rm -v "$PWD":/lab -w /lab python:3.10-slim \
  sh -c "pip install -q -r training/requirements.txt pytest && pytest tests/ -v"
```

On Windows PowerShell, replace `"$PWD"` with `"${PWD}"`.

Or locally, in a virtual environment (Python 3.10 – 3.13):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r training/requirements.txt pytest
pytest tests/ -v
```

On macOS you may see `RuntimeWarning: ... encountered in matmul` warnings. They come from Apple's Accelerate math library and are harmless, and the tests still pass. They do not appear inside Docker.

| Test file | What it checks |
|---|---|
| `tests/test_preprocess.py` | row count, `duration` dropped, snake_case columns, the `previously_contacted` flag, pipeline output shape with no NaNs, unseen categories handled |
| `tests/test_train.py` | `evaluate()` returns all metrics in [0, 1], ROC-AUC > 0.75, `train.main()` writes the model, preprocessor and metrics |

CI: `.github/workflows/ci.yml` runs the tests and then builds both Docker images on every push or pull request to `main`.

## 📁 Project Structure

```
.
├── api/
│   ├── Dockerfile.api
│   ├── requirements.txt
│   ├── app.py               # FastAPI service
│   └── ui/index.html        # Web interface
├── training/
│   ├── Dockerfile.train
│   ├── requirements.txt
│   ├── preprocess.py        # load/clean data, feature engineering, preprocessing pipeline
│   └── train.py             # trains 3 models, saves the best one
├── data/
│   └── bank_marketing.csv   # UCI Bank Marketing (bank-additional-full)
├── tests/
│   ├── test_preprocess.py
│   └── test_train.py
├── .github/workflows/ci.yml   # GitHub Actions: tests + image builds
├── docker-compose.yml
├── .gitignore
└── README.md
```

## 🛠️ Tech Stack

- **ML:** scikit-learn, pandas, numpy
- **API:** FastAPI, uvicorn
- **Infra:** Docker, Docker Compose (Python 3.10 slim images)
- **CI:** GitHub Actions
- **Dataset:** UCI Bank Marketing, 41,188 rows
