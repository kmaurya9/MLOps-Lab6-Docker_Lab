"""
Train several classifiers to predict whether a bank client subscribes to a
term deposit, compare them on a held-out test set and save the best one.
"""

import json
import os
import pickle
import time

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from preprocess import TARGET_COL, build_preprocess_pipeline, load_data

DATA_PATH = os.getenv("DATA_PATH", "/app/data/bank_marketing.csv")
MODEL_DIR = os.getenv("MODEL_DIR", "/app/model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocess.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Only ~11% of clients subscribe, so the linear and forest models are told to
# weight the minority class more heavily.
CANDIDATES = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=150, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE
    ),
}


def evaluate(model, X_test, y_test) -> dict:
    """Return the standard binary classification metrics for a fitted model."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }


def main():
    print(f"Loading data from {DATA_PATH} ...")
    df = load_data(DATA_PATH)
    y = (df[TARGET_COL] == "yes").astype(int)
    X = df.drop(columns=[TARGET_COL])
    print(f"  {len(df)} rows, positive rate = {y.mean():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Fit the preprocessor on the training split only, so no test data leaks in
    preprocessor = build_preprocess_pipeline()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    results = {}
    best_name, best_model, best_f1 = None, None, -1.0

    for name, clf in CANDIDATES.items():
        print(f"\nTraining {name} ...")
        start = time.time()
        clf.fit(X_train_t, y_train)
        elapsed = round(time.time() - start, 2)

        metrics = evaluate(clf, X_test_t, y_test)
        metrics["train_time_sec"] = elapsed
        results[name] = metrics
        for key, value in metrics.items():
            print(f"  {key:<15}: {value}")

        if metrics["f1"] > best_f1:
            best_name, best_model, best_f1 = name, clf, metrics["f1"]

    print(f"\nBest model: {best_name} (F1 = {best_f1})")

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)
    with open(PREPROCESSOR_PATH, "wb") as f:
        pickle.dump(preprocessor, f)

    report = {
        "best_model": best_name,
        "selection_metric": "f1",
        "dataset_rows": len(df),
        "test_size": TEST_SIZE,
        "all_results": results,
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Saved model, preprocessor and metrics to {MODEL_DIR}")
    print("Training complete.")


if __name__ == "__main__":
    main()
