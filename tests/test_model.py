import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METRICS_PATH = PROCESSED_DATA_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = PROCESSED_DATA_DIR / "feature_importance.png"


@pytest.fixture(scope="module", autouse=True)
def train_models():
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src" / "train.py")],
        cwd=PROJECT_ROOT,
        check=True,
    )


def test_training_creates_model_metrics_and_feature_chart(train_models):
    assert MODEL_PATH.is_file()
    assert METRICS_PATH.is_file()
    assert FEATURE_IMPORTANCE_PATH.is_file()

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert set(metrics["models"]) == {"Random Forest", "XGBoost"}
    assert metrics["selected_model"] in metrics["models"]
    assert len(metrics["top_features"]) == 15
    assert FEATURE_IMPORTANCE_PATH.stat().st_size > 0


def test_selected_model_has_required_test_performance(train_models):
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    selected_metrics = metrics["selected_metrics"]

    assert selected_metrics["f1"] > 0.50
    assert selected_metrics["roc_auc"] > 0.80


def test_saved_model_predicts_valid_probabilities_for_test_rows(train_models):
    X_test = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv")
    y_test = pd.read_csv(PROCESSED_DATA_DIR / "y_test.csv")
    model = joblib.load(MODEL_PATH)
    probabilities = model.predict_proba(X_test)[:, 1]

    assert len(probabilities) == len(y_test)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
