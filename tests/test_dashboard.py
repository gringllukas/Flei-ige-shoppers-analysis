import json

import joblib
import matplotlib.image
import numpy as np
import pandas as pd

from app import (
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RAW_DATA_PATH,
    encode_session,
    predict_purchase_probability,
)


def test_session_prediction_uses_saved_model_feature_schema():
    model = joblib.load(MODEL_PATH)
    session = {
        "Administrative": 2,
        "Administrative_Duration": 30.0,
        "Informational": 1,
        "Informational_Duration": 10.0,
        "ProductRelated": 15,
        "ProductRelated_Duration": 600.0,
        "BounceRates": 0.01,
        "ExitRates": 0.02,
        "PageValues": 5.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
        "OperatingSystems": 1,
        "Browser": 1,
        "Region": 1,
        "TrafficType": 2,
    }

    features = encode_session(session, model.feature_names_in_)
    probability = predict_purchase_probability(session, model)

    assert features.shape == (1, 75)
    assert list(features.columns) == list(model.feature_names_in_)
    assert np.isfinite(probability)
    assert 0 <= probability <= 1


def test_dashboard_artifacts_load_without_errors():
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    sessions = pd.read_csv(RAW_DATA_PATH)
    chart = matplotlib.image.imread(FEATURE_IMPORTANCE_PATH)

    assert model.n_features_in_ == 75
    assert "selected_metrics" in metrics
    assert not sessions.empty
    assert chart.size > 0
