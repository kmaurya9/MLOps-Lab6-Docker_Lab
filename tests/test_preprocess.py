"""Unit tests for training/preprocess.py."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

from preprocess import (  # noqa: E402
    CATEGORICAL_COLS, DERIVED_COLS, NUMERIC_COLS, TARGET_COL,
    add_features, build_preprocess_pipeline, load_data,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "bank_marketing.csv")


@pytest.fixture(scope="module")
def df():
    return load_data(DATA_PATH)


def test_load_data_shape(df):
    assert len(df) == 41188
    assert TARGET_COL in df.columns


def test_duration_is_dropped(df):
    assert "duration" not in df.columns


def test_column_names_are_snake_case(df):
    assert not any("." in c for c in df.columns)
    for col in NUMERIC_COLS + CATEGORICAL_COLS + DERIVED_COLS:
        assert col in df.columns


def test_previously_contacted_flag():
    out = add_features(pd.DataFrame({"pdays": [999, 0, 6]}))
    assert out["previously_contacted"].tolist() == [0, 1, 1]


def test_pipeline_output(df):
    X = df.drop(columns=[TARGET_COL])
    X_t = build_preprocess_pipeline().fit_transform(X)
    assert X_t.shape[0] == len(df)
    # numeric + derived columns plus at least one one-hot column per categorical
    assert X_t.shape[1] > len(NUMERIC_COLS) + len(DERIVED_COLS) + len(CATEGORICAL_COLS)
    assert not np.isnan(X_t).any()


def test_pipeline_ignores_unseen_category(df):
    X = df.drop(columns=[TARGET_COL])
    pipeline = build_preprocess_pipeline().fit(X)
    row = X.iloc[[0]].copy()
    row["month"] = "jan"  # never appears in the training data
    assert pipeline.transform(row).shape[0] == 1
