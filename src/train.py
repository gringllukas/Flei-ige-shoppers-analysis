import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = PROCESSED_DATA_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = PROCESSED_DATA_DIR / "feature_importance.png"


def load_processed_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load the pre-split, training-fitted feature matrices and target vectors."""
    X_train = pd.read_csv(PROCESSED_DATA_DIR / "X_train.csv")
    X_test = pd.read_csv(PROCESSED_DATA_DIR / "X_test.csv")
    y_train = pd.read_csv(PROCESSED_DATA_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(PROCESSED_DATA_DIR / "y_test.csv").squeeze("columns")
    return X_train, X_test, y_train, y_test


def evaluate_model(
    model: RandomForestClassifier | XGBClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Calculate positive-class metrics at the classifier's default threshold."""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    return {
        "f1": float(f1_score(y_test, predictions, pos_label=True)),
        "precision": float(
            precision_score(y_test, predictions, pos_label=True, zero_division=0)
        ),
        "recall": float(recall_score(y_test, predictions, pos_label=True)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }


def save_feature_importance(
    model: RandomForestClassifier | XGBClassifier,
    feature_names: list[str],
    model_name: str,
) -> list[dict[str, float | str]]:
    """Save a horizontal bar chart of the selected model's 15 strongest features."""
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top_features = importances.nlargest(15).sort_values()

    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(top_features.index, top_features.values, color="#2878B5")
    axis.set_title(f"Top 15 Feature Importances ({model_name})")
    axis.set_xlabel("Feature importance")
    axis.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FEATURE_IMPORTANCE_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [
        {"feature": feature, "importance": float(importance)}
        for feature, importance in top_features.sort_values(ascending=False).items()
    ]


def main() -> None:
    X_train, X_test, y_train, y_test = load_processed_data()
    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())
    if positive_count == 0:
        raise ValueError("Training data contains no positive Revenue examples.")

    models: dict[str, RandomForestClassifier | XGBClassifier] = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=negative_count / positive_count,
            random_state=42,
            eval_metric="logloss",
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics[name] = evaluate_model(model, X_test, y_test)

    selected_name = max(models, key=lambda name: metrics[name]["f1"])
    selected_model = models[selected_name]

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(selected_model, MODEL_PATH)

    top_features = save_feature_importance(
        selected_model,
        X_train.columns.tolist(),
        selected_name,
    )
    results = {
        "models": metrics,
        "selected_model": selected_name,
        "selected_metrics": metrics[selected_name],
        "top_features": top_features,
    }
    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(results, metrics_file, indent=2)
        metrics_file.write("\n")

    print(f"{'Model':<16} {'F1':>8} {'Precision':>12} {'Recall':>10} {'ROC-AUC':>10}")
    for name, scores in metrics.items():
        print(
            f"{name:<16} {scores['f1']:>8.4f} {scores['precision']:>12.4f} "
            f"{scores['recall']:>10.4f} {scores['roc_auc']:>10.4f}"
        )
    print(f"\nSelected model by test F1: {selected_name}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved feature importance chart: {FEATURE_IMPORTANCE_PATH}")
    print("Top predictive features: " + ", ".join(item["feature"] for item in top_features))


if __name__ == "__main__":
    main()
