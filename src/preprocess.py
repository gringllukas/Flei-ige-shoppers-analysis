from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

if __package__:
    from src.eda import RAW_DATA_PATH, PROCESSED_DATA_DIR, load_data
else:
    from eda import RAW_DATA_PATH, PROCESSED_DATA_DIR, load_data


NUMERIC_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_COLUMNS = [
    "Month",
    "VisitorType",
    "Weekend",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]


def run_preprocessing(
    raw_data_path: Path | str = RAW_DATA_PATH,
    output_dir: Path | str = PROCESSED_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split, encode, and save the shoppers dataset without training/test leakage."""
    data = load_data(raw_data_path)
    X = data[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS]
    y = data["Revenue"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    transformer = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_COLUMNS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    X_train_encoded = pd.DataFrame(
        transformer.fit_transform(X_train),
        columns=transformer.get_feature_names_out(),
        index=X_train.index,
    )
    X_test_encoded = pd.DataFrame(
        transformer.transform(X_test),
        columns=transformer.get_feature_names_out(),
        index=X_test.index,
    )

    y_train_frame = y_train.to_frame()
    y_test_frame = y_test.to_frame()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    X_train_encoded.to_csv(output_path / "X_train.csv", index=False)
    X_test_encoded.to_csv(output_path / "X_test.csv", index=False)
    y_train_frame.to_csv(output_path / "y_train.csv", index=False)
    y_test_frame.to_csv(output_path / "y_test.csv", index=False)

    return X_train_encoded, X_test_encoded, y_train_frame, y_test_frame


def main() -> None:
    X_train, X_test, y_train, y_test = run_preprocessing()
    print(f"Saved preprocessing outputs to {PROCESSED_DATA_DIR}")
    print(f"Training rows: {len(X_train)}; test rows: {len(X_test)}")
    print(f"Encoded feature count: {X_train.shape[1]}")
    print(
        "Purchase rate (train/test): "
        f"{y_train['Revenue'].mean():.2%} / {y_test['Revenue'].mean():.2%}"
    )


if __name__ == "__main__":
    main()
