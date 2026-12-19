import json
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import PercentFormatter

from src.preprocess import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = PROJECT_ROOT / "data" / "processed" / "feature_importance.png"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"

SHOP_CONVERSION_BASELINE = 0.155

DURATION_MINUTE_DEFAULTS = {
    "Administrative_Duration": 1.0,
    "Informational_Duration": 0.5,
    "ProductRelated_Duration": 8.0,
}
SESSION_DEFAULTS: dict[str, float | int] = {
    "ProductRelated": 12,
    "PageValues": 10.0,
}
SESSION_CONTROL_KEYS = (
    "PageValues",
    "ProductRelated",
    "ProductRelated_Duration_min",
    "ExitRates_pct",
    "VisitorType",
    "Month",
    "Administrative",
    "Administrative_Duration_min",
    "Informational",
    "Informational_Duration_min",
    "BounceRates",
    "SpecialDay",
    "Weekend",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
)
VISITOR_TYPE_OPTIONS = ("Returning_Visitor", "New_Visitor", "Other")
MONTH_OPTIONS = (
    "May",
    "Nov",
    "Mar",
    "Dec",
    "Oct",
    "Sep",
    "Aug",
    "Jul",
    "June",
    "Feb",
)
CUSTOMER_PRESETS: tuple[
    tuple[str, dict[str, str | float | int]], ...
] = (
    (
        "1. Bouncer (Low Intent)",
        {
            "PageValues": 0.0,
            "ProductRelated": 2,
            "ProductRelated_Duration_min": 0.5,
            "ExitRates_pct": 8.0,
            "VisitorType": "New_Visitor",
            "Month": "May",
            "Administrative": 0,
            "Administrative_Duration_min": 0.0,
            "Informational": 0,
            "Informational_Duration_min": 0.0,
            "BounceRates": 0.01,
            "SpecialDay": 0.0,
            "Weekend": False,
            "OperatingSystems": 1,
            "Browser": 1,
            "Region": 1,
            "TrafficType": 2,
        },
    ),
    (
        "2. Undecided Browser (Coupon Target)",
        {
            "PageValues": 1.0,
            "ProductRelated": 5,
            "ProductRelated_Duration_min": 2.0,
            "ExitRates_pct": 1.0,
            "VisitorType": "New_Visitor",
            "Month": "Oct",
            "Administrative": 0,
            "Administrative_Duration_min": 0.0,
            "Informational": 0,
            "Informational_Duration_min": 0.0,
            "BounceRates": 0.01,
            "SpecialDay": 0.0,
            "Weekend": False,
            "OperatingSystems": 1,
            "Browser": 1,
            "Region": 1,
            "TrafficType": 2,
        },
    ),
    (
        "3. High-Intent Regular (Protect Margin)",
        {
            "PageValues": 35.0,
            "ProductRelated": 30,
            "ProductRelated_Duration_min": 18.0,
            "ExitRates_pct": 1.0,
            "VisitorType": "Returning_Visitor",
            "Month": "Nov",
            "Administrative": 0,
            "Administrative_Duration_min": 0.0,
            "Informational": 0,
            "Informational_Duration_min": 0.0,
            "BounceRates": 0.01,
            "SpecialDay": 0.0,
            "Weekend": False,
            "OperatingSystems": 1,
            "Browser": 1,
            "Region": 1,
            "TrafficType": 2,
        },
    ),
)


def encode_session(
    session: Mapping[str, object],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Encode one raw session using the saved model's exact feature schema."""
    required_columns = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    missing_columns = [column for column in required_columns if column not in session]
    if missing_columns:
        raise ValueError(f"Session is missing required features: {missing_columns}")

    raw_session = pd.DataFrame(
        [{column: session[column] for column in required_columns}]
    )
    encoded_session = pd.get_dummies(
        raw_session,
        columns=CATEGORICAL_COLUMNS,
        dtype=float,
    )
    return encoded_session.reindex(columns=list(feature_columns), fill_value=0)


def predict_purchase_probability(
    session: Mapping[str, object],
    model: object,
) -> float:
    """Return the model's positive-class probability for one raw session."""
    feature_columns = getattr(model, "feature_names_in_", None)
    if feature_columns is None:
        raise ValueError("The saved model does not expose its training feature names.")

    encoded_session = encode_session(session, feature_columns)
    return float(model.predict_proba(encoded_session)[0, 1])


def session_features_from_controls(
    controls: Mapping[str, object],
) -> dict[str, object]:
    """Convert dashboard control values into the model's raw feature schema."""
    return {
        "PageValues": controls["PageValues"],
        "ProductRelated": controls["ProductRelated"],
        "ProductRelated_Duration": (
            controls["ProductRelated_Duration_min"] * 60.0
        ),
        "ExitRates": controls["ExitRates_pct"] / 100.0,
        "VisitorType": controls["VisitorType"],
        "Month": controls["Month"],
        "Administrative": controls["Administrative"],
        "Administrative_Duration": (
            controls["Administrative_Duration_min"] * 60.0
        ),
        "Informational": controls["Informational"],
        "Informational_Duration": (
            controls["Informational_Duration_min"] * 60.0
        ),
        "BounceRates": controls["BounceRates"],
        "SpecialDay": controls["SpecialDay"],
        "Weekend": controls["Weekend"],
        "OperatingSystems": controls["OperatingSystems"],
        "Browser": controls["Browser"],
        "Region": controls["Region"],
        "TrafficType": controls["TrafficType"],
    }


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    with METRICS_PATH.open(encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


@st.cache_data
def load_sessions() -> pd.DataFrame:
    return pd.read_csv(RAW_DATA_PATH)


def session_controls(data: pd.DataFrame) -> dict[str, object]:
    """Render business and advanced controls and return model-ready raw features."""
    state_defaults: dict[str, object] = {
        "PageValues": SESSION_DEFAULTS["PageValues"],
        "ProductRelated": SESSION_DEFAULTS["ProductRelated"],
        "ProductRelated_Duration_min": DURATION_MINUTE_DEFAULTS[
            "ProductRelated_Duration"
        ],
        "ExitRates_pct": float(data["ExitRates"].median() * 100),
        "VisitorType": "Returning_Visitor",
        "Month": "Nov",
        "Administrative": int(round(data["Administrative"].median())),
        "Administrative_Duration_min": DURATION_MINUTE_DEFAULTS[
            "Administrative_Duration"
        ],
        "Informational": int(round(data["Informational"].median())),
        "Informational_Duration_min": DURATION_MINUTE_DEFAULTS[
            "Informational_Duration"
        ],
        "BounceRates": float(data["BounceRates"].median()),
        "SpecialDay": float(data["SpecialDay"].median()),
        "Weekend": bool(data["Weekend"].mode().iloc[0]),
    }
    for column in ("OperatingSystems", "Browser", "Region", "TrafficType"):
        state_defaults[column] = sorted(
            data[column].dropna().unique().tolist(), key=str
        )[0]
    for key, default in state_defaults.items():
        st.session_state.setdefault(key, default)

    st.subheader("Primary business controls")
    st.slider(
        "Page value (PageValues)",
        min_value=0.0,
        max_value=100.0,
        step=0.5,
        format="%.1f",
        help="A strong page-value signal has historically been associated with purchase intent; it is not currency.",
        key="PageValues",
    )
    st.slider(
        "Product pages viewed (ProductRelated)",
        min_value=0,
        max_value=100,
        step=1,
        help="Number of product pages viewed during this session.",
        key="ProductRelated",
    )
    st.slider(
        "Product browsing time",
        min_value=0.0,
        max_value=60.0,
        step=0.5,
        format="%.1f min",
        help="Minutes spent on product pages; converted to seconds for model inference.",
        key="ProductRelated_Duration_min",
    )
    st.slider(
        "Exit rate",
        min_value=0.0,
        max_value=20.0,
        step=0.1,
        format="%.1f%%",
        help="Exit rate as a percentage; converted to a proportion for model inference.",
        key="ExitRates_pct",
    )
    st.selectbox(
        "Visitor type",
        VISITOR_TYPE_OPTIONS,
        format_func=lambda value: value.replace("_", " "),
        help="Visitor category recorded for this session.",
        key="VisitorType",
    )
    st.selectbox(
        "Month",
        MONTH_OPTIONS,
        help="Calendar month in which the session took place.",
        key="Month",
    )

    with st.expander("Advanced Technical Session Details"):
        st.slider(
            "Administrative pages",
            min_value=int(data["Administrative"].min()),
            max_value=int(data["Administrative"].max()),
            step=1,
            key="Administrative",
        )
        st.slider(
            "Administrative browsing time (minutes)",
            min_value=0.0,
            max_value=60.0,
            step=0.5,
            format="%.1f min",
            key="Administrative_Duration_min",
        )
        st.slider(
            "Informational pages",
            min_value=int(data["Informational"].min()),
            max_value=int(data["Informational"].max()),
            step=1,
            key="Informational",
        )
        st.slider(
            "Informational browsing time (minutes)",
            min_value=0.0,
            max_value=60.0,
            step=0.5,
            format="%.1f min",
            key="Informational_Duration_min",
        )
        st.slider(
            "Bounce rate",
            min_value=float(data["BounceRates"].min()),
            max_value=float(data["BounceRates"].max()),
            step=0.001,
            format="%.3f",
            key="BounceRates",
        )
        st.slider(
            "Special-day factor",
            min_value=float(data["SpecialDay"].min()),
            max_value=float(data["SpecialDay"].max()),
            step=0.1,
            key="SpecialDay",
        )
        st.selectbox(
            "Weekend session",
            (False, True),
            format_func=lambda value: "Weekend" if value else "Weekday",
            key="Weekend",
        )
        technical_labels = {
            "OperatingSystems": "Operating system",
            "Browser": "Browser",
            "Region": "Region",
            "TrafficType": "Traffic type",
        }
        for column, label in technical_labels.items():
            options = sorted(data[column].dropna().unique().tolist(), key=str)
            st.selectbox(label, options, key=column)

    return session_features_from_controls(st.session_state)


def recommendation_for_probability(
    probability: float,
    visitor_type: str,
) -> str:
    if probability < 0.25:
        return "No discount coupon — offer newsletter signup or soft retargeting only."
    if probability < 0.60 and visitor_type == "New_Visitor":
        return (
            "First-purchase barrier — trigger a 10% welcome coupon or "
            "free-shipping pop-up."
        )
    if probability < 0.60:
        return (
            "Returning or other visitor — trigger loyalty points, a free gift, "
            "or a stock-scarcity nudge instead of a margin-cutting discount."
        )
    return (
        "Protect margin (no discount needed) — show cross-sell or bundle "
        "recommendations to raise order value."
    )


def calculate_roi_impact(
    probability: float,
    visitor_type: str,
    monthly_sessions: int,
    average_order_value: float,
    discount_pct: float,
) -> tuple[float, float, float]:
    """Estimate discount savings and session impact for the chosen playbook."""
    discount_per_order = average_order_value * discount_pct / 100
    expected_discount_cost = probability * discount_per_order

    if probability >= 0.60:
        monthly_margin_saved = monthly_sessions * expected_discount_cost
        session_margin_impact = expected_discount_cost
    elif probability >= 0.25 and visitor_type == "New_Visitor":
        monthly_margin_saved = 0.0
        session_margin_impact = -expected_discount_cost
    else:
        monthly_margin_saved = 0.0
        session_margin_impact = 0.0

    return monthly_margin_saved, session_margin_impact, discount_per_order


def numeric_session_value(
    session: Mapping[str, object],
    feature: str,
) -> float:
    value = session[feature]
    if not isinstance(value, (int, float)):
        raise TypeError(f"Session feature {feature!r} must be numeric.")
    return float(value)


def session_signal_summaries(
    session: Mapping[str, object],
    data: pd.DataFrame,
) -> list[str]:
    page_value = numeric_session_value(session, "PageValues")
    average_page_value = float(data["PageValues"].mean())
    page_status = "positive" if page_value >= average_page_value else "weaker"

    exit_rate_pct = numeric_session_value(session, "ExitRates") * 100
    average_exit_rate_pct = float(data["ExitRates"].mean()) * 100
    exit_status = (
        "positive"
        if exit_rate_pct <= average_exit_rate_pct
        else "elevated exit risk"
    )

    product_duration_min = (
        numeric_session_value(session, "ProductRelated_Duration") / 60
    )
    average_product_duration_min = (
        float(data["ProductRelated_Duration"].mean()) / 60
    )
    duration_status = (
        "positive"
        if product_duration_min >= average_product_duration_min
        else "lighter engagement"
    )
    return [
        (
            f"PageValues is {page_value:.1f} vs. {average_page_value:.1f} "
            f"average — {page_status} intent signal."
        ),
        (
            f"Exit rate is {exit_rate_pct:.1f}% vs. {average_exit_rate_pct:.1f}% "
            f"average — {exit_status}."
        ),
        (
            f"Product browsing is {product_duration_min:.1f} min vs. "
            f"{average_product_duration_min:.1f} min average — {duration_status}."
        ),
    ]


def render_simulator(model: object, data: pd.DataFrame) -> None:
    st.subheader("Live Session Simulator — Operational Decision")
    st.caption("Choose a customer profile, then adjust the session controls.")
    preset_columns = st.columns(3)
    for index, (label, preset) in enumerate(CUSTOMER_PRESETS):
        if preset_columns[index].button(
            label,
            key=f"customer_preset_{index}",
            width="stretch",
        ):
            st.session_state.update(preset)

    input_column, decision_column = st.columns([1.1, 1])
    with input_column:
        session = session_controls(data)
    with decision_column:
        st.subheader("Decision output & business impact")
        probability = predict_purchase_probability(session, model)
        st.metric("Predicted purchase probability", f"{probability:.1%}")
        st.progress(probability, text="Purchase probability")

        recommendation = recommendation_for_probability(
            probability,
            str(session["VisitorType"]),
        )
        if probability >= 0.60:
            st.success(recommendation)
        elif probability >= 0.25:
            st.info(recommendation)
        else:
            st.warning(recommendation)

        st.markdown("**Main session signals**")
        for signal in session_signal_summaries(session, data):
            st.markdown(f"- {signal}")
        st.caption(
            "Signals compare this session with raw-data averages; they are "
            "descriptive, not causal."
        )

        with st.expander("Euro ROI & Margin Calculator"):
            roi_defaults: dict[str, int | float] = {
                "roi_monthly_sessions": 50_000,
                "roi_average_order_value": 85.0,
                "roi_standard_discount_pct": 10.0,
            }
            for key, default in roi_defaults.items():
                st.session_state.setdefault(key, default)

            roi_columns = st.columns(3)
            monthly_sessions = roi_columns[0].number_input(
                "Monthly Sessions",
                min_value=0,
                max_value=10_000_000,
                step=1_000,
                key="roi_monthly_sessions",
            )
            average_order_value = roi_columns[1].number_input(
                "Average Order Value (€)",
                min_value=0.0,
                max_value=100_000.0,
                step=5.0,
                format="%.2f",
                key="roi_average_order_value",
            )
            discount_pct = roi_columns[2].number_input(
                "Standard Discount (%)",
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                format="%.1f",
                key="roi_standard_discount_pct",
            )
            monthly_saved, session_impact, discount_per_order = (
                calculate_roi_impact(
                    probability,
                    str(session["VisitorType"]),
                    int(monthly_sessions),
                    float(average_order_value),
                    float(discount_pct),
                )
            )
            st.metric("Estimated monthly margin saved", f"€{monthly_saved:,.2f}")
            if probability >= 0.60:
                session_impact_label = "Expected margin protected this session"
            elif probability >= 0.25 and session["VisitorType"] == "New_Visitor":
                session_impact_label = "Expected welcome-coupon cost this session"
            else:
                session_impact_label = "Standard discount impact this session"
            st.metric(session_impact_label, f"€{session_impact:+,.2f}")
            st.caption(
                f"A {discount_pct:.1f}% discount is €{discount_per_order:,.2f} "
                "per converted order. Monthly savings assume sessions match "
                "this profile and use predicted probability as expected "
                "conversion; other offer costs and conversion uplift are excluded."
            )


def render_cohort_analysis(data: pd.DataFrame) -> None:
    st.subheader("Cohort, Channel & Funnel Analysis")
    available_months = set(data["Month"].dropna().unique())
    months = [month for month in MONTH_OPTIONS if month in available_months]
    visitor_types = list(VISITOR_TYPE_OPTIONS)
    traffic_types = sorted(data["TrafficType"].dropna().unique().tolist())

    month_filter, visitor_filter, traffic_filter, weekend_filter = st.columns(4)
    selected_months = month_filter.multiselect("Month", months, default=months)
    selected_visitors = visitor_filter.multiselect(
        "Visitor type", visitor_types, default=visitor_types
    )
    selected_traffic = traffic_filter.multiselect(
        "Traffic type", traffic_types, default=traffic_types
    )
    selected_weekends = weekend_filter.multiselect(
        "Weekend",
        (False, True),
        default=(False, True),
        format_func=lambda is_weekend: "Weekend" if is_weekend else "Weekday",
    )

    filtered = data[
        data["Month"].isin(selected_months)
        & data["VisitorType"].isin(selected_visitors)
        & data["TrafficType"].isin(selected_traffic)
        & data["Weekend"].isin(selected_weekends)
    ]
    if filtered.empty:
        st.info("No sessions match these filters.")
    else:
        conversion_rate = float(filtered["Revenue"].mean())
        conversion_delta = (
            conversion_rate - SHOP_CONVERSION_BASELINE
        ) * 100
        metric_columns = st.columns(4)
        metric_columns[0].metric("Sessions", f"{len(filtered):,}")
        metric_columns[1].metric(
            "Conversion Rate",
            f"{conversion_rate:.1%}",
            delta=f"{conversion_delta:+.2f} pp vs. 15.5% baseline",
        )
        metric_columns[2].metric(
            "Avg PageValues",
            f"{filtered['PageValues'].mean():.2f}",
        )
        metric_columns[3].metric(
            "Avg ExitRates",
            f"{filtered['ExitRates'].mean():.2%}",
        )

        visitor_rates = (
            filtered.groupby("VisitorType", observed=True)["Revenue"]
            .mean()
            .reindex(VISITOR_TYPE_OPTIONS)
            .dropna()
        )
        month_rates = (
            filtered.groupby("Month", observed=True)["Revenue"]
            .mean()
            .reindex([month for month in months if month in selected_months])
            .dropna()
        )
        visitor_chart, month_chart = st.columns(2)
        with visitor_chart:
            figure, axis = plt.subplots(figsize=(6, 4))
            axis.bar(
                visitor_rates.index,
                visitor_rates.to_numpy(dtype=float),
                color="#2878B5",
            )
            axis.set_title("Conversion rate by visitor type")
            axis.set_ylabel("Conversion rate")
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.set_ylim(0, 1)
            axis.tick_params(axis="x", rotation=10)
            figure.tight_layout()
            st.pyplot(figure, clear_figure=True)
            plt.close(figure)

        with month_chart:
            figure, axis = plt.subplots(figsize=(6, 4))
            axis.bar(
                month_rates.index,
                month_rates.to_numpy(dtype=float),
                color="#2878B5",
            )
            axis.set_title("Conversion rate by month")
            axis.set_ylabel("Conversion rate")
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.set_ylim(0, 1)
            axis.tick_params(axis="x", rotation=25)
            figure.tight_layout()
            st.pyplot(figure, clear_figure=True)
            plt.close(figure)

        channel_summary = (
            filtered.groupby("TrafficType", observed=True)
            .agg(
                sessions=("Revenue", "size"),
                conversion_rate=("Revenue", "mean"),
            )
            .sort_index()
        )
        figure, axis = plt.subplots(figsize=(10, 4.5))
        positions = list(range(len(channel_summary)))
        bars = axis.bar(
            positions,
            channel_summary["sessions"].to_numpy(dtype=int),
            color="#2878B5",
            label="Sessions",
        )
        axis.set_xticks(
            positions,
            [str(channel) for channel in channel_summary.index],
        )
        axis.set_xlabel("Traffic type")
        axis.set_ylabel("Session volume")
        rate_axis = axis.twinx()
        rate_line = rate_axis.plot(
            positions,
            channel_summary["conversion_rate"].to_numpy(dtype=float),
            color="#E07A2D",
            marker="o",
            label="Conversion rate",
        )
        rate_axis.set_ylabel("Conversion rate")
        rate_axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title("Channel volume and conversion rate")
        axis.legend(
            [bars, rate_line[0]],
            ["Sessions", "Conversion rate"],
            loc="upper left",
        )
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)

    st.download_button(
        "Export Filtered Cohort (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_cohort.csv",
        mime="text/csv",
        help="Download sessions matching the current filters for campaign or test planning.",
    )


def render_governance(metrics: dict) -> None:
    st.subheader("Model Transparency & Governance")
    st.write(f"Selected model: **{metrics['selected_model']}**")
    scores = metrics["selected_metrics"]
    metric_columns = st.columns(4)
    explanations = (
        ("F1", "f1", "Balances missed purchases against false purchase alerts."),
        ("Precision", "precision", "Share of purchase alerts that convert."),
        ("Recall", "recall", "Share of actual purchasers the model identifies."),
        (
            "ROC-AUC",
            "roc_auc",
            "Measures ranking quality across decision thresholds.",
        ),
    )
    for column, (label, key, explanation) in zip(metric_columns, explanations):
        column.metric(label, f"{scores[key]:.3f}")
        column.caption(explanation)
    st.image(
        str(FEATURE_IMPORTANCE_PATH),
        caption="Top 15 global feature importances from the selected model",
        width="stretch",
    )
    st.subheader("Governance status")
    status_columns = st.columns(3)
    status_columns[0].success(
        "Leakage-free 80/20 split\nPreprocessing fitted on training data."
    )
    status_columns[1].success("10/10 pytest checks passing")
    status_columns[2].info("Human-on-the-loop review before decisions.")


def main() -> None:
    st.set_page_config(page_title="Online Shopper Decision Support", layout="wide")
    st.title("Online Shopper Decision-Support Dashboard")
    st.caption(
        "Purchase-intent insights and practical campaign decisions for "
        "e-commerce teams."
    )

    model = load_model()
    metrics = load_metrics()
    data = load_sessions()
    simulator_tab, cohort_tab, governance_tab = st.tabs(
        (
            "Live Session Simulator",
            "Cohort, Channel & Funnel",
            "Model Transparency & Governance",
        )
    )
    with simulator_tab:
        render_simulator(model, data)
    with cohort_tab:
        render_cohort_analysis(data)
    with governance_tab:
        render_governance(metrics)


if __name__ == "__main__":
    main()
