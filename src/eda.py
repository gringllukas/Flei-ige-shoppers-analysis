from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

NUMERIC_COLUMNS = [
    "PageValues",
    "ExitRates",
    "BounceRates",
    "ProductRelated",
    "ProductRelated_Duration",
]

UNIQUE_VALUE_COLUMNS = [
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Month",
]


def load_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw shoppers dataset and normalize the Revenue target."""
    data_path = Path(path)
    df = pd.read_csv(data_path)

    if df["Revenue"].dtype != bool:
        df["Revenue"] = df["Revenue"].astype(str).str.strip().str.lower().map(
            {"true": True, "false": False}
        )
        if df["Revenue"].isna().any():
            raise ValueError("Revenue contains values that are neither True nor False")

    return df


def print_eda_summary(df: pd.DataFrame) -> None:
    """Print the requested exploratory data analysis summary."""
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    print("\nClass distribution of Revenue:")
    counts = df["Revenue"].value_counts().sort_index()
    percentages = df["Revenue"].value_counts(normalize=True).sort_index() * 100
    distribution = pd.DataFrame({"Count": counts, "Percentage": percentages})
    print(distribution.to_string(formatters={"Percentage": "{:.2f}%".format}))

    print("\nSummary statistics split by Revenue:")
    print(df.groupby("Revenue", sort=True)[NUMERIC_COLUMNS].describe().to_string())

    print("\nUnique value counts:")
    print(df[UNIQUE_VALUE_COLUMNS].nunique().to_string())


def save_charts(
    df: pd.DataFrame, output_dir: Path | str = PROCESSED_DATA_DIR
) -> list[Path]:
    """Create and save the two requested clean PNG charts."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    purchase_counts = df["Revenue"].value_counts().sort_index()
    labels = ["Non-purchase", "Purchase"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        labels,
        [purchase_counts.get(False, 0), purchase_counts.get(True, 0)],
        color=["#6baed6", "#31a354"],
        width=0.6,
    )
    ax.set_title("Purchase vs. Non-purchase Sessions")
    ax.set_ylabel("Number of Sessions")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.bar_label(bars, padding=3)
    fig.tight_layout()
    count_chart_path = output_path / "purchase_vs_non_purchase.png"
    fig.savefig(count_chart_path, dpi=150)
    plt.close(fig)

    month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    purchase_rate = (
        df.assign(
            Revenue=df["Revenue"].astype(float),
            Month=pd.Categorical(df["Month"], categories=month_order, ordered=True),
        )
        .groupby(["Month", "VisitorType"], observed=False)["Revenue"]
        .mean()
        .mul(100)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    visitor_types = list(purchase_rate["VisitorType"].drop_duplicates())
    present_months = [month for month in month_order if month in purchase_rate["Month"].values]
    x = range(len(present_months))
    width = 0.8 / max(len(visitor_types), 1)

    for index, visitor_type in enumerate(visitor_types):
        subset = purchase_rate[purchase_rate["VisitorType"] == visitor_type]
        rates = [
            float(
                subset.loc[subset["Month"] == month, "Revenue"].iloc[0]
            )
            if not subset.loc[subset["Month"] == month, "Revenue"].empty
            else 0.0
            for month in present_months
        ]
        offset = (index - (len(visitor_types) - 1) / 2) * width
        ax.bar(
            [position + offset for position in x],
            rates,
            width=width,
            label=visitor_type,
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(present_months)
    ax.set_title("Purchase Rate by Visitor Type and Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Purchase Rate (%)")
    ax.set_ylim(bottom=0)
    ax.legend(title="Visitor Type")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    rate_chart_path = output_path / "purchase_rate_by_visitor_month.png"
    fig.savefig(rate_chart_path, dpi=150)
    plt.close(fig)

    return [count_chart_path, rate_chart_path]


# Backward-friendly aliases for test and notebook callers.
create_charts = save_charts
generate_charts = save_charts
run_eda = print_eda_summary


def main() -> list[Path]:
    df = load_data()
    print_eda_summary(df)
    chart_paths = save_charts(df)
    print("\nSaved charts:")
    for chart_path in chart_paths:
        print(chart_path)
    return chart_paths


if __name__ == "__main__":
    main()
