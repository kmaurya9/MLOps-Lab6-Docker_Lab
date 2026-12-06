"""FastAPI service that predicts whether a bank client will subscribe to a term deposit."""

import json
import logging
import os
import pickle
from typing import List, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "info").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("bank_api")

MODEL_DIR = os.getenv("MODEL_DIR", "/app/model")
UI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")
MAX_BATCH = 100
NOT_CONTACTED = 999  # same sentinel as training/preprocess.py

app = FastAPI(
    title="Term Deposit Subscription API",
    description="Predicts whether a bank client will subscribe to a term deposit.",
    version="1.0.0",
)


# --- Load artifacts produced by the training container -----------------------
def _load_artifacts():
    try:
        with open(os.path.join(MODEL_DIR, "model.pkl"), "rb") as f:
            mdl = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "preprocess.pkl"), "rb") as f:
            prep = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
            mets = json.load(f)
        logger.info("Loaded model artifacts from %s (best model: %s)", MODEL_DIR, mets.get("best_model"))
        return mdl, prep, mets
    except FileNotFoundError:
        logger.warning("No model artifacts in %s - prediction endpoints will return 503", MODEL_DIR)
        return None, None, {}


model, preprocessor, metrics_data = _load_artifacts()


# --- Schemas -----------------------------------------------------------------
YesNoUnknown = Literal["no", "yes", "unknown"]


class ClientData(BaseModel):
    # Client profile
    age: int = Field(..., ge=17, le=100)
    job: Literal[
        "admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown",
    ]
    marital: Literal["divorced", "married", "single", "unknown"]
    education: Literal[
        "basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
        "professional.course", "university.degree", "unknown",
    ]
    default: YesNoUnknown
    housing: YesNoUnknown
    loan: YesNoUnknown
    # Current campaign contact
    contact: Literal["cellular", "telephone"]
    month: Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    day_of_week: Literal["mon", "tue", "wed", "thu", "fri"]
    campaign: int = Field(..., ge=1, description="Contacts made during this campaign")
    # Previous campaign
    pdays: int = Field(..., ge=0, description="Days since last contact (999 = never contacted)")
    previous: int = Field(..., ge=0, description="Contacts before this campaign")
    poutcome: Literal["failure", "nonexistent", "success"]
    # Economic indicators at the time of contact
    emp_var_rate: float
    cons_price_idx: float
    cons_conf_idx: float
    euribor3m: float
    nr_employed: float

    model_config = ConfigDict(json_schema_extra={"example": {
        "age": 35, "job": "admin.", "marital": "married", "education": "university.degree",
        "default": "no", "housing": "yes", "loan": "no",
        "contact": "cellular", "month": "may", "day_of_week": "thu", "campaign": 1,
        "pdays": 999, "previous": 0, "poutcome": "nonexistent",
        "emp_var_rate": -1.8, "cons_price_idx": 92.893, "cons_conf_idx": -46.2,
        "euribor3m": 1.299, "nr_employed": 5099.1,
    }})


class PredictionResponse(BaseModel):
    subscribe_probability: float
    likelihood: Literal["Low", "Medium", "High"]


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]


# --- Helpers -----------------------------------------------------------------
def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror of preprocess.add_features() used during training."""
    df["previously_contacted"] = (df["pdays"] != NOT_CONTACTED).astype(int)
    return df


def _likelihood(prob: float) -> str:
    if prob < 0.3:
        return "Low"
    if prob < 0.6:
        return "Medium"
    return "High"


def _predict(clients: List[ClientData]) -> List[PredictionResponse]:
    df = _add_features(pd.DataFrame([c.model_dump() for c in clients]))
    probs = model.predict_proba(preprocessor.transform(df))[:, 1]
    return [
        PredictionResponse(subscribe_probability=round(float(p), 4), likelihood=_likelihood(p))
        for p in probs
    ]


def _require_model():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded - run the trainer first")


# --- Endpoints ---------------------------------------------------------------
@app.get("/")
def root():
    return {"message": "Term Deposit Subscription API is running", "ui": "/ui/", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/version")
def version():
    return {
        "api_version": app.version,
        "model_type": metrics_data.get("best_model", "unknown"),
        "dataset": "UCI Bank Marketing (bank-additional-full)",
        "dataset_rows": metrics_data.get("dataset_rows"),
    }


@app.get("/metrics")
def metrics():
    """Training metrics for every candidate model."""
    if not metrics_data:
        raise HTTPException(status_code=404, detail="No metrics available")
    return metrics_data


@app.post("/predict", response_model=PredictionResponse)
def predict(client: ClientData):
    _require_model()
    result = _predict([client])[0]
    logger.info(
        "predict age=%s job=%s month=%s -> %.4f (%s)",
        client.age, client.job, client.month, result.subscribe_probability, result.likelihood,
    )
    return result


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(clients: List[ClientData]):
    """Predict for up to 100 clients in one request."""
    _require_model()
    if not clients:
        raise HTTPException(status_code=400, detail="Send at least one client")
    if len(clients) > MAX_BATCH:
        raise HTTPException(status_code=400, detail=f"Max {MAX_BATCH} clients per batch")
    predictions = _predict(clients)
    logger.info("batch predict: %d clients", len(predictions))
    return BatchPredictionResponse(predictions=predictions)


# Web UI (index.html) served at /ui/
app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")
