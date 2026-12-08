from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from src.eda import RAW_DATA_PATH, load_data
from src.preprocess import run_preprocessing


def test_preprocessing_saves_leakage_free_stratified_numeric_features(tmp_path):
    X_train, X_test, y_train, y_test = run_preprocessing(
        RAW_DATA_PATH,
        tmp_path,
    )

    assert "Revenue" not in X_train.columns
    assert "Revenue" not in X_test.columns
    assert list(X_train.columns) == list(X_test.columns)
    assert X_train.shape[1] > 10
    assert X_train.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0
    assert all(
        is_numeric_dtype(dtype) or is_bool_dtype(dtype)
        for dtype in X_train.dtypes
    )
    assert all(
        is_numeric_dtype(dtype) or is_bool_dtype(dtype)
        for dtype in X_test.dtypes
    )

    overall_rate = load_data(RAW_DATA_PATH)["Revenue"].mean()
    assert abs(y_train["Revenue"].mean() - overall_rate) < 0.002
    assert abs(y_test["Revenue"].mean() - overall_rate) < 0.002

    for filename in ("X_train.csv", "X_test.csv", "y_train.csv", "y_test.csv"):
        assert (Path(tmp_path) / filename).is_file()
