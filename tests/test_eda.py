from pathlib import Path

import pandas as pd

from src.eda import load_data, print_eda_summary, save_charts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def test_raw_dataset_shape_and_missing_values():
    df = pd.read_csv(RAW_DATA_PATH)

    assert df.shape == (12330, 18)
    assert df.isna().sum().sum() == 0


def test_revenue_is_boolean_and_imbalanced():
    df = load_data(RAW_DATA_PATH)

    assert df["Revenue"].dtype == bool
    true_percentage = df["Revenue"].mean() * 100
    assert abs(true_percentage - 15.5) < 0.2


def test_eda_runs_and_creates_two_png_files(tmp_path, capsys):
    df = load_data(RAW_DATA_PATH)

    print_eda_summary(df)
    output = capsys.readouterr().out
    assert "Total rows: 12330" in output
    assert "Missing values per column:" in output

    chart_paths = save_charts(df, tmp_path)

    assert len(chart_paths) == 2
    assert all(chart_path.exists() for chart_path in chart_paths)
    assert all(chart_path.suffix == ".png" for chart_path in chart_paths)
    assert all(chart_path.stat().st_size > 0 for chart_path in chart_paths)


def test_phase_one_chart_files_exist_after_script_run():
    assert (PROCESSED_DATA_DIR / "purchase_vs_non_purchase.png").exists()
    assert (PROCESSED_DATA_DIR / "purchase_rate_by_visitor_month.png").exists()
