"""Tests for training/train.py."""

import json
import os
import pickle
import sys

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

import train  # noqa: E402
from preprocess import TARGET_COL, build_preprocess_pipeline, load_data  # noqa: E402

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "bank_marketing.csv")


@pytest.fixture(scope="module")
def fitted():
    df = load_data(DATA_PATH)
    y = (df[TARGET_COL] == "yes").astype(int)
    X = df.drop(columns=[TARGET_COL])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = build_preprocess_pipeline()
    model = LogisticRegression(max_iter=1000).fit(pipeline.fit_transform(X_train), y_train)
    return model, pipeline.transform(X_test), y_test


def test_evaluate_returns_all_metrics(fitted):
    metrics = train.evaluate(*fitted)
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert 0 <= metrics[key] <= 1


def test_model_beats_random_ranking(fitted):
    # Accuracy is misleading here (~89% of clients say "no"), so check ROC-AUC
    assert train.evaluate(*fitted)["roc_auc"] > 0.75


def test_main_writes_artifacts(tmp_path, monkeypatch):
    """Run the full training script on a small sample and check its outputs."""
    sample = tmp_path / "sample.csv"
    raw = pd.read_csv(DATA_PATH, sep=";")
    raw.sample(3000, random_state=0).to_csv(sample, sep=";", index=False)

    monkeypatch.setattr(train, "DATA_PATH", str(sample))
    monkeypatch.setattr(train, "MODEL_DIR", str(tmp_path / "model"))
    monkeypatch.setattr(train, "MODEL_PATH", str(tmp_path / "model" / "model.pkl"))
    monkeypatch.setattr(train, "PREPROCESSOR_PATH", str(tmp_path / "model" / "preprocess.pkl"))
    monkeypatch.setattr(train, "METRICS_PATH", str(tmp_path / "model" / "metrics.json"))
    train.main()

    report = json.loads((tmp_path / "model" / "metrics.json").read_text())
    assert report["best_model"] in train.CANDIDATES
    assert set(report["all_results"]) == set(train.CANDIDATES)
    with open(tmp_path / "model" / "model.pkl", "rb") as f:
        assert hasattr(pickle.load(f), "predict_proba")
