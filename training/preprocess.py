"""Data loading and feature preprocessing for the bank marketing dataset."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "y"

CATEGORICAL_COLS = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]

NUMERIC_COLS = [
    "age", "campaign", "pdays", "previous",
    "emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed",
]

# Engineered in add_features(); computed the same way at serving time.
DERIVED_COLS = ["previously_contacted"]

# pdays == 999 means the client was never contacted in an earlier campaign.
NOT_CONTACTED = 999


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Must stay in sync with api/app.py."""
    df = df.copy()
    df["previously_contacted"] = (df["pdays"] != NOT_CONTACTED).astype(int)
    return df


def load_data(path: str) -> pd.DataFrame:
    """Load and clean the raw bank marketing CSV (semicolon separated)."""
    df = pd.read_csv(path, sep=";")

    # Column names like "emp.var.rate" are awkward in Python/JSON -> snake_case
    df.columns = [c.replace(".", "_") for c in df.columns]

    # Call duration is only known after the call ends, so it leaks the outcome
    # and cannot be used for a realistic model.
    df = df.drop(columns=["duration"])

    return add_features(df)


def build_preprocess_pipeline() -> Pipeline:
    """Scale numeric features and one-hot encode categorical ones."""
    transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS + DERIVED_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )
    return Pipeline(steps=[("preprocessor", transformer)])
