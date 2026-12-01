from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "datasets"
CLEAN_DATA_PATH = DATA_DIR / "cleaned_healthcare_dataset.csv"
SOURCE_DATA_PATH = DATA_DIR / "full_dataset.csv"
MODEL_PATH = DATA_DIR / "selected_healthcare_prediction_model.pkl"
MODEL_COMPARISON_PATH = DATA_DIR / "final_model_comparison.csv"

REQUIRED_COLUMNS = {
    "patient_id",
    "age_range",
    "age_midpoint",
    "gender",
    "ethnicity",
    "region",
    "icd10_code",
    "condition",
    "severity",
    "onset_year",
    "medication",
    "num_visits",
    "adherence_pct",
    "systolic_bp",
    "diastolic_bp",
    "heart_rate",
    "cholesterol_mg_dl",
    "bmi",
    "outcome",
    "adverse_outcome",
}
AGE_ORDER = ["0-17", "18-29", "30-44", "45-59", "60-74", "75-99"]
AGE_BOUNDS = [(0, 17), (18, 29), (30, 44), (45, 59), (60, 74), (75, 99)]
COLORS = ["#0f766e", "#2563eb", "#f59e0b", "#8b5cf6", "#e11d48", "#64748b"]
DISCLAIMER = "For academic demonstration only. Not for clinical decisions."
# Matches the saved Logistic Regression pipeline's default binary prediction cutoff.
DECISION_THRESHOLD = 0.5
FILTER_KEYS = [
    "filter_year_range",
    "filter_region",
    "filter_condition",
    "filter_outcome",
    "filter_age_range",
    "filter_gender",
    "filter_severity",
]


st.set_page_config(
    page_title="High-Risk Patient Prediction System",
    page_icon="🏥",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    [data-testid="stForm"] [data-testid="stVerticalBlock"] {
        gap: 0.5rem !important;
    }
    [data-testid="stMetric"] {
        background: #f8fbfb; border: 1px solid #dce8e7;
        padding: 1rem; border-radius: 0.8rem;
    }
    .st-key-analytics_kpi_cards [data-testid="stMetric"] {
        min-height: 7rem;
        height: 100%;
        box-sizing: border-box;
        padding: 1.1rem 1.15rem;
        background: #f0f8f7 !important;
        border: 1px solid #c8dedb !important;
        border-left: 4px solid #0f766e !important;
        border-radius: 0.85rem;
        box-shadow: 0 3px 10px rgba(15, 23, 42, 0.06);
        color: #17252a !important;
        transition: box-shadow 150ms ease, transform 150ms ease;
    }
    .st-key-analytics_kpi_cards [data-testid="stMetric"]:hover {
        box-shadow: 0 7px 18px rgba(15, 23, 42, 0.12);
        transform: translateY(-2px);
    }
    .st-key-analytics_kpi_cards [data-testid="column"]:nth-child(2)
    [data-testid="stMetric"] {
        background: #fff8eb !important;
        border-color: #f0ddb8 !important;
        border-left-color: #d97706 !important;
    }
    .st-key-analytics_kpi_cards [data-testid="column"]:nth-child(3)
    [data-testid="stMetric"] {
        background: #fff1f2 !important;
        border-color: #f2cbd0 !important;
        border-left-color: #be123c !important;
    }
    .st-key-analytics_kpi_cards [data-testid="column"]:nth-child(4)
    [data-testid="stMetric"] {
        background: #f1f4fb !important;
        border-color: #d3dced !important;
        border-left-color: #4f46e5 !important;
    }
    .st-key-analytics_kpi_cards [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.045em;
        text-transform: uppercase;
    }
    .st-key-analytics_kpi_cards [data-testid="stMetricLabel"] p {
        color: inherit !important;
    }
    .st-key-analytics_kpi_cards [data-testid="stMetricValue"],
    .st-key-analytics_kpi_cards [data-testid="stMetricValue"] * {
        color: #17252a !important;
        font-size: clamp(1.05rem, 1.6vw, 1.65rem) !important;
        font-weight: 750 !important;
        line-height: 1.2 !important;
        overflow-wrap: anywhere;
    }
    [data-testid="stFormSubmitButton"] button {
        background-color: #0f766e !important;
        border: 1px solid #5eead4 !important;
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background-color: #115e59 !important;
        border-color: #99f6e4 !important;
        color: #ffffff !important;
    }
    [data-testid="stFormSubmitButton"] button:focus-visible {
        outline: 3px solid #5eead4 !important;
        outline-offset: 2px !important;
    }
    [class*="st-key-risk_result_"] {
        background: #17212b !important;
        border: 1px solid #64748b !important;
        color: #f8fafc !important;
        border-radius: 1rem;
        padding: 0.8rem 1.1rem 0.4rem;
    }
    .st-key-risk_result_high {
        background: #351a22 !important;
        border-color: #f87171 !important;
    }
    .st-key-risk_result_low {
        background: #123226 !important;
        border-color: #4ade80 !important;
    }
    [class*="st-key-risk_result_"] h3 {margin-top: 0.2rem; margin-bottom: 0.4rem;}
    .st-key-risk_result_high h3 {color: #fca5a5 !important;}
    .st-key-risk_result_low h3 {color: #86efac !important;}
    [class*="st-key-risk_result_"] p,
    [class*="st-key-risk_result_"] h3 {
        color: #f8fafc !important;
    }
    .risk-probability {
        color: #ffffff;
        font-size: clamp(2.5rem, 6vw, 4rem);
        font-weight: 800;
        line-height: 1.1;
        margin: 0.25rem 0 0;
    }
    .risk-probability-label {
        color: #e2e8f0;
        font-size: 1rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(SOURCE_DATA_PATH)
    cleaned = pd.read_csv(CLEAN_DATA_PATH)
    missing_columns = REQUIRED_COLUMNS.difference(cleaned.columns)
    if missing_columns:
        raise ValueError(
            "The cleaned dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if cleaned["patient_id"].isna().any():
        raise ValueError("The cleaned dataset contains missing patient IDs.")
    if cleaned["patient_id"].duplicated().any():
        raise ValueError("The cleaned dataset contains duplicate patient IDs.")
    if cleaned["adverse_outcome"].isna().any() or not set(
        cleaned["adverse_outcome"].unique()
    ).issubset({0, 1}):
        raise ValueError("adverse_outcome must contain only non-missing 0/1 values.")
    if cleaned[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("The cleaned dataset contains missing required values.")
    return source, cleaned


@st.cache_resource(show_spinner="Loading saved prediction model...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved prediction model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    return pd.read_csv(MODEL_COMPARISON_PATH)


def standardize_gender(values: pd.Series) -> pd.Series:
    stripped = values.astype("string").str.strip()
    normalized = stripped.str.casefold().map({"female": "Female", "male": "Male"})
    return normalized.fillna(stripped).astype(str)


def rate_label(value: float) -> str:
    return f"{value:.1%}"


def logistic_regression_contributions(
    model, patient: pd.DataFrame
) -> Optional[pd.DataFrame]:
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    if not isinstance(estimator, LogisticRegression):
        return None

    preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
    if preprocessor is None:
        raise ValueError(
            "The logistic-regression model is missing its preprocessing pipeline."
        )
    if estimator.coef_.shape[0] != 1 or len(estimator.classes_) != 2:
        raise ValueError("Expected a binary logistic-regression model.")

    adverse_class_index = list(estimator.classes_).index(1)
    coefficient_direction = 1 if adverse_class_index == 1 else -1
    coefficients = estimator.coef_[0] * coefficient_direction

    feature_sources = []
    numeric_features = set()
    for _, transformer, columns in preprocessor.transformers_:
        if isinstance(columns, str):
            columns = [columns]
        else:
            columns = list(columns)
        if transformer == "drop":
            continue
        if isinstance(transformer, OneHotEncoder):
            for index, column in enumerate(columns):
                count = len(transformer.categories_[index])
                drop_indices = getattr(transformer, "drop_idx_", None)
                if drop_indices is not None and drop_indices[index] is not None:
                    count -= 1
                feature_sources.extend([column] * count)
        else:
            transformed_names = (
                columns
                if transformer == "passthrough"
                else transformer.get_feature_names_out(columns)
            )
            if len(transformed_names) != len(columns):
                raise ValueError(
                    "The preprocessing pipeline has an unsupported feature mapping."
                )
            feature_sources.extend(columns)
            numeric_features.update(columns)

    transformed = preprocessor.transform(patient)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed_row = transformed[0]
    if len(feature_sources) != len(coefficients) or len(transformed_row) != len(
        coefficients
    ):
        raise ValueError(
            "The transformed features do not match the model coefficients."
        )

    contributions = {column: 0.0 for column in patient.columns}
    numeric_details = {}
    for column, coefficient, value in zip(
        feature_sources, coefficients, transformed_row
    ):
        contributions[column] += float(coefficient * value)
        if column in numeric_features:
            numeric_details[column] = {
                "Coefficient": float(coefficient),
                "Transformed Value": float(value),
            }

    return pd.DataFrame(
        [
            {
                "Feature": column,
                "Contribution": contribution,
                "Coefficient": numeric_details.get(column, {}).get("Coefficient"),
                "Transformed Value": numeric_details.get(column, {}).get(
                    "Transformed Value"
                ),
            }
            for column, contribution in contributions.items()
        ]
    )


def render_filters(data: pd.DataFrame) -> pd.DataFrame:
    years = data["onset_year"].dropna().astype(int)
    year_bounds = (int(years.min()), int(years.max()))
    if st.sidebar.button("Reset filters", use_container_width=True):
        for key in FILTER_KEYS:
            st.session_state.pop(key, None)
        st.rerun()

    with st.sidebar.expander("Time period", expanded=False):
        year_range = st.slider(
            "Condition onset year",
            min_value=year_bounds[0],
            max_value=year_bounds[1],
            value=year_bounds,
            key="filter_year_range",
        )

    selections = {}
    with st.sidebar.expander("Patient profile", expanded=False):
        for label, field, options in [
            ("Region", "region", sorted(data["region"].dropna().astype(str).unique())),
            ("Age group", "age_range", AGE_ORDER),
            ("Gender", "gender", sorted(data["gender"].dropna().astype(str).unique())),
        ]:
            selections[field] = st.multiselect(
                label,
                options,
                default=[],
                key=f"filter_{field}",
                help="Leave empty to include all.",
            )

    with st.sidebar.expander("Condition and outcome", expanded=False):
        for label, field, options in [
            (
                "Condition",
                "condition",
                sorted(data["condition"].dropna().astype(str).unique()),
            ),
            ("Outcome", "outcome", sorted(data["outcome"].dropna().astype(str).unique())),
            (
                "Severity",
                "severity",
                sorted(data["severity"].dropna().astype(str).unique()),
            ),
        ]:
            selections[field] = st.multiselect(
                label,
                options,
                default=[],
                key=f"filter_{field}",
                help="Leave empty to include all.",
            )

    selected = data[data["onset_year"].between(*year_range)]
    for field, values in selections.items():
        if values:
            selected = selected[selected[field].isin(values)]
    return selected


def render_data_quality(source: pd.DataFrame, cleaned: pd.DataFrame) -> None:
    source_duplicate_ids = int(source["patient_id"].duplicated().sum())
    clean_missing_cells = int(cleaned[list(REQUIRED_COLUMNS)].isna().sum().sum())
    clean_duplicate_ids = int(cleaned["patient_id"].duplicated().sum())
    source_unique_ids = int(source["patient_id"].nunique())
    checks = [
        {
            "Validation check": "Unique patient IDs in cleaned data",
            "Result": f"{len(cleaned) - clean_duplicate_ids:,} / {len(cleaned):,}",
            "Status": "PASS" if clean_duplicate_ids == 0 else "REVIEW",
        },
        {
            "Validation check": "Missing required cells in cleaned data",
            "Result": f"{clean_missing_cells:,}",
            "Status": "PASS" if clean_missing_cells == 0 else "REVIEW",
        },
        {
            "Validation check": "Binary adverse-outcome target",
            "Result": ", ".join(
                map(str, sorted(cleaned["adverse_outcome"].unique().tolist()))
            ),
            "Status": (
                "PASS"
                if set(cleaned["adverse_outcome"].unique()).issubset({0, 1})
                else "REVIEW"
            ),
        },
        {
            "Validation check": "Cleaned rows match unique source patients",
            "Result": f"{len(cleaned):,} cleaned / {source_unique_ids:,} source IDs",
            "Status": "PASS" if len(cleaned) == source_unique_ids else "REVIEW",
        },
    ]
    quality_columns = st.columns(4)
    quality_columns[0].metric("Source records", f"{len(source):,}")
    quality_columns[1].metric("Cleaned records", f"{len(cleaned):,}")
    quality_columns[2].metric("Duplicate source IDs", f"{source_duplicate_ids:,}")
    quality_columns[3].metric(
        "Missing cells in source", f"{int(source.isna().sum().sum()):,}"
    )
    st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
    st.caption(
        "Gender labels are whitespace-trimmed and casing-normalized for analysis. "
        "The source file is not modified."
    )


def render_analytics(source: pd.DataFrame, cleaned: pd.DataFrame) -> None:
    st.title("Analytics Dashboard")
    st.caption("Explore population patterns and recorded outcomes in the supplied data.")

    data = cleaned.copy()
    data["gender"] = standardize_gender(data["gender"])
    filtered = render_filters(data)
    if filtered.empty:
        st.warning("No patient records match these filters. Adjust or reset the selections.")
        return

    total_patients = int(filtered["patient_id"].nunique())
    adverse_rate = float(filtered["adverse_outcome"].mean())
    severe_cases = int(filtered["severity"].eq("Severe").sum())
    most_common_condition = str(filtered["condition"].value_counts().idxmax())

    with st.container(key="analytics_kpi_cards"):
        kpis = st.columns(4)
        kpis[0].metric("Total patients", f"{total_patients:,}")
        kpis[1].metric(
            "Adverse outcome rate",
            rate_label(adverse_rate),
            help="Share of records where adverse_outcome = 1.",
        )
        kpis[2].metric("Severe cases", f"{severe_cases:,}")
        kpis[3].metric("Most common condition", most_common_condition)
    st.caption(
        "Rates use the current selection. The supplied target marks Deteriorated "
        "and Deceased outcomes as adverse."
    )

    year_summary = (
        filtered.groupby("onset_year", as_index=False)
        .agg(
            Patient_records=("patient_id", "size"),
            Adverse_rate=("adverse_outcome", "mean"),
        )
        .sort_values("onset_year")
    )
    year_chart = go.Figure()
    year_chart.add_trace(
        go.Bar(
            x=year_summary["onset_year"],
            y=year_summary["Patient_records"],
            name="Patient records",
            marker_color="#2563eb",
            yaxis="y",
        )
    )
    year_chart.add_trace(
        go.Scatter(
            x=year_summary["onset_year"],
            y=year_summary["Adverse_rate"] * 100,
            name="Adverse outcome rate",
            mode="lines+markers",
            line={"color": "#f59e0b", "width": 3},
            yaxis="y2",
        )
    )
    year_chart.update_layout(
        title="Patient records and adverse rate by year",
        xaxis_title="Condition onset year",
        yaxis={"title": "Patient records"},
        yaxis2={
            "title": "Adverse rate (%)",
            "overlaying": "y",
            "side": "right",
            "rangemode": "tozero",
        },
        legend={"orientation": "h", "y": 1.12},
        margin={"t": 70, "b": 35},
        height=360,
    )

    condition_summary = (
        filtered.groupby("condition", as_index=False)
        .agg(
            Patient_records=("patient_id", "size"),
            Adverse_rate=("adverse_outcome", "mean"),
        )
        .nlargest(10, "Patient_records")
        .sort_values("Adverse_rate")
    )
    condition_chart = px.bar(
        condition_summary,
        x="Adverse_rate",
        y="condition",
        orientation="h",
        color="Adverse_rate",
        color_continuous_scale=["#99d6d0", "#0f766e"],
        hover_data={"Patient_records": True, "Adverse_rate": ":.1%"},
        labels={"Adverse_rate": "Adverse outcome rate", "condition": "Condition"},
        title="Adverse outcome rate by top 10 conditions",
    )
    condition_chart.update_xaxes(tickformat=".0%")
    condition_chart.update_layout(
        coloraxis_showscale=False, margin={"l": 10, "r": 10}, height=360
    )

    age_summary = (
        filtered.groupby(["age_range", "gender"], as_index=False)
        .size()
        .rename(columns={"size": "Patient_records"})
    )
    age_summary["age_range"] = pd.Categorical(
        age_summary["age_range"], categories=AGE_ORDER, ordered=True
    )
    age_summary = age_summary.sort_values("age_range")
    age_chart = px.bar(
        age_summary,
        x="age_range",
        y="Patient_records",
        color="gender",
        barmode="group",
        color_discrete_sequence=COLORS,
        labels={
            "age_range": "Age group",
            "Patient_records": "Patient records",
            "gender": "Gender",
        },
        title="Patient records by age group and gender",
    )
    age_chart.update_layout(margin={"t": 60, "b": 35}, height=360)

    outcome_summary = (
        filtered.groupby(["severity", "outcome"], as_index=False)
        .size()
        .rename(columns={"size": "Patient_records"})
    )
    outcome_chart = px.bar(
        outcome_summary,
        x="severity",
        y="Patient_records",
        color="outcome",
        barmode="stack",
        category_orders={"severity": ["Mild", "Moderate", "Severe"]},
        color_discrete_sequence=COLORS,
        labels={
            "severity": "Recorded severity",
            "Patient_records": "Patient records",
            "outcome": "Recorded outcome",
        },
        title="Recorded outcomes by severity",
    )
    outcome_chart.update_layout(margin={"t": 60, "b": 35}, height=360)

    left, right = st.columns(2)
    left.plotly_chart(year_chart, width="stretch")
    right.plotly_chart(condition_chart, width="stretch")
    left.plotly_chart(age_chart, width="stretch")
    right.plotly_chart(outcome_chart, width="stretch")

    condition_counts = filtered["condition"].value_counts()
    largest_condition = str(condition_counts.index[0])
    largest_count = int(condition_counts.iloc[0])
    condition_rates = (
        filtered.groupby("condition")["adverse_outcome"]
        .agg(["mean", "size"])
        .query("size >= 30")
        .sort_values("mean", ascending=False)
    )
    severity_rates = (
        filtered.groupby("severity")["adverse_outcome"]
        .agg(["mean", "size"])
        .sort_values("mean", ascending=False)
    )

    st.subheader("Key insights")
    insight_columns = st.columns(3)
    with insight_columns[0]:
        with st.container(border=True):
            st.caption("Largest condition group")
            st.markdown(
                f"**{largest_condition}**  \n"
                f"{largest_count:,} records ({largest_count / total_patients:.1%})"
            )
    with insight_columns[1]:
        with st.container(border=True):
            st.caption("Highest condition adverse rate (n >= 30)")
            if condition_rates.empty:
                st.markdown("No condition group meets the 30-record threshold.")
            else:
                highest_condition = str(condition_rates.index[0])
                highest_rate = float(condition_rates.iloc[0]["mean"])
                highest_count = int(condition_rates.iloc[0]["size"])
                st.markdown(
                    f"**{highest_condition}**  \n"
                    f"{rate_label(highest_rate)} ({highest_count:,} records)"
                )
    with insight_columns[2]:
        with st.container(border=True):
            st.caption("Highest severity adverse rate")
            top_severity = str(severity_rates.index[0])
            top_severity_rate = float(severity_rates.iloc[0]["mean"])
            st.markdown(
                f"**{top_severity}**  \n{rate_label(top_severity_rate)}"
            )
    st.caption("Observed rates are descriptive and unadjusted.")

    with st.expander("Data quality and download", expanded=False):
        render_data_quality(source, cleaned)
        st.download_button(
            "Download filtered records",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="healthcare_filtered_records.csv",
            mime="text/csv",
        )


def render_prediction(data: pd.DataFrame) -> None:
    st.title("High-Risk Patient Prediction System")
    st.caption("Enter a patient profile to view the saved model's prediction.")
    model = load_model()
    midpoint_by_age_range = (
        data.groupby("age_range")["age_midpoint"].median().astype(int).to_dict()
    )
    gender_options = sorted(standardize_gender(data["gender"]).unique())
    age_default = int(data["age_midpoint"].median())

    with st.form("patient_risk_form"):
        with st.container(border=True):
            st.subheader("Patient Details")
            demographic_columns = st.columns(3)
            age = demographic_columns[0].number_input(
                "Age (years)",
                min_value=0,
                max_value=99,
                value=age_default,
                help="The model uses the matching dataset age group and midpoint.",
            )
            age_range = next(
                (
                    label
                    for (lower, upper), label in zip(AGE_BOUNDS, AGE_ORDER)
                    if lower <= age <= upper
                ),
                None,
            )
            demographic_columns[1].text_input(
                "Dataset age group",
                value=age_range or "Not available",
                disabled=True,
                help="Derived from age using the existing dataset age bands.",
            )
            gender = demographic_columns[2].selectbox("Gender", gender_options)

            profile_columns = st.columns(3)
            ethnicity = profile_columns[0].selectbox(
                "Ethnicity", sorted(data["ethnicity"].dropna().astype(str).unique())
            )
            region = profile_columns[1].selectbox(
                "Region", sorted(data["region"].dropna().astype(str).unique())
            )
            profile_columns[2].caption(
                "Age group and model midpoint are derived from age."
            )

        with st.container(border=True):
            st.subheader("Condition and Medication")
            condition_columns = st.columns(3)
            condition = condition_columns[0].selectbox(
                "Condition", sorted(data["condition"].dropna().astype(str).unique())
            )
            condition_codes = sorted(
                data.loc[data["condition"].eq(condition), "icd10_code"]
                .dropna()
                .astype(str)
                .unique()
            )
            code_options = condition_codes or sorted(
                data["icd10_code"].dropna().astype(str).unique()
            )
            icd10_code = condition_columns[1].selectbox(
                "ICD-10 code",
                code_options,
                disabled=len(condition_codes) == 1,
                help=(
                    "Automatically matched to this condition."
                    if len(condition_codes) == 1
                    else "Choose a code; no single matching code is available."
                ),
            )
            severity = condition_columns[2].selectbox(
                "Severity", sorted(data["severity"].dropna().astype(str).unique())
            )

            medication_columns = st.columns(3)
            medication = medication_columns[0].selectbox(
                "Medication", sorted(data["medication"].dropna().astype(str).unique())
            )
            onset_year = medication_columns[1].number_input(
                "Condition onset year",
                min_value=int(data["onset_year"].min()),
                max_value=int(data["onset_year"].max()),
                value=int(data["onset_year"].median()),
                help="Calendar year the condition began.",
            )

        with st.container(border=True):
            st.subheader("Clinical Measurements")
            visit_columns = st.columns(3)
            num_visits = visit_columns[0].number_input(
                "Number of visits",
                min_value=int(data["num_visits"].min()),
                max_value=int(data["num_visits"].max()),
                value=int(data["num_visits"].median()),
                help="Recorded visit count.",
            )
            adherence_pct = visit_columns[1].number_input(
                "Medication adherence (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(data["adherence_pct"].median()),
                step=1.0,
                help="Percentage from 0 to 100.",
            )
            systolic_bp = visit_columns[2].number_input(
                "Systolic blood pressure (mmHg)",
                min_value=int(data["systolic_bp"].min()),
                max_value=int(data["systolic_bp"].max()),
                value=int(data["systolic_bp"].median()),
                help="Systolic reading in mmHg.",
            )

            measure_columns = st.columns(3)
            diastolic_bp = measure_columns[0].number_input(
                "Diastolic blood pressure (mmHg)",
                min_value=int(data["diastolic_bp"].min()),
                max_value=int(data["diastolic_bp"].max()),
                value=int(data["diastolic_bp"].median()),
                help="Diastolic reading in mmHg.",
            )
            heart_rate = measure_columns[1].number_input(
                "Heart rate (bpm)",
                min_value=int(data["heart_rate"].min()),
                max_value=int(data["heart_rate"].max()),
                value=int(data["heart_rate"].median()),
                help="Beats per minute.",
            )
            cholesterol = measure_columns[2].number_input(
                "Cholesterol (mg/dL)",
                min_value=float(data["cholesterol_mg_dl"].min()),
                max_value=float(data["cholesterol_mg_dl"].max()),
                value=float(data["cholesterol_mg_dl"].median()),
                step=1.0,
                help="Total cholesterol in mg/dL.",
            )

            bmi_columns = st.columns(3)
            bmi = bmi_columns[0].number_input(
                "BMI (kg/m²)",
                min_value=float(data["bmi"].min()),
                max_value=float(data["bmi"].max()),
                value=float(data["bmi"].median()),
                step=0.1,
                help="Body mass index in kg/m².",
            )

        submitted = st.form_submit_button(
            "Check Risk", type="primary", width="stretch"
        )

    if submitted:
        if age_range is None or age_range not in midpoint_by_age_range:
            st.warning("Please enter an age in a supported dataset age group.")
        elif diastolic_bp >= systolic_bp:
            st.error(
                "Diastolic blood pressure must be lower than systolic blood pressure."
            )
        else:
            patient = pd.DataFrame(
                [
                    {
                        "age_range": age_range,
                        "age_midpoint": midpoint_by_age_range[age_range],
                        "gender": gender,
                        "ethnicity": ethnicity,
                        "region": region,
                        "icd10_code": icd10_code,
                        "condition": condition,
                        "severity": severity,
                        "onset_year": onset_year,
                        "medication": medication,
                        "num_visits": num_visits,
                        "adherence_pct": adherence_pct,
                        "systolic_bp": systolic_bp,
                        "diastolic_bp": diastolic_bp,
                        "heart_rate": heart_rate,
                        "cholesterol_mg_dl": cholesterol,
                        "bmi": bmi,
                    }
                ]
            )
            classes = list(model.classes_)
            if 1 not in classes:
                raise ValueError("Saved model does not expose the adverse class (1).")
            risk_score = None
            if hasattr(model, "predict_proba"):
                risk_score = float(model.predict_proba(patient)[0][classes.index(1)])
            is_high_risk = (
                risk_score >= DECISION_THRESHOLD
                if risk_score is not None
                else int(model.predict(patient)[0]) == 1
            )
            risk_label = (
                "At or above the risk cutoff"
                if is_high_risk
                else "Below the risk cutoff"
            )
            predicted_class = (
                "Adverse outcome (class 1)"
                if is_high_risk
                else "Non-adverse outcome (class 0)"
            )
            result_tone = "high" if is_high_risk else "low"
            with st.container(border=True, key=f"risk_result_{result_tone}"):
                st.markdown(f"### {risk_label}")
                st.markdown(f"**Predicted class:** {predicted_class}")
                st.markdown(
                    f"**Decision cutoff:** {rate_label(DECISION_THRESHOLD)}"
                )
                if risk_score is not None:
                    st.markdown(
                        f'<div class="risk-probability">{rate_label(risk_score)}</div>'
                        '<div class="risk-probability-label">'
                        "Adverse-outcome probability</div>",
                        unsafe_allow_html=True,
                    )
                    st.progress(risk_score)

            contributions = logistic_regression_contributions(model, patient)
            if contributions is not None:
                st.subheader("Why this prediction?")
                rounded_zero = contributions["Contribution"].round(3).eq(0)
                zero_detail_features = ["adherence_pct", "onset_year"]
                zero_detail_rows = contributions.loc[
                    contributions["Feature"].isin(zero_detail_features)
                    & rounded_zero
                ]
                visible_contributions = contributions.loc[~rounded_zero]
                visible_contributions = visible_contributions.assign(
                    Magnitude=visible_contributions["Contribution"].abs()
                )
                raising_factors = visible_contributions.loc[
                    visible_contributions["Contribution"] > 0
                ].nlargest(3, "Magnitude")
                lowering_factors = visible_contributions.loc[
                    visible_contributions["Contribution"] < 0
                ].nlargest(3, "Magnitude")

                def feature_name(feature: str) -> str:
                    return {
                        "icd10_code": "ICD-10 Code",
                        "bmi": "BMI",
                        "num_visits": "Number of Visits",
                        "adherence_pct": "Medication Adherence (%)",
                    }.get(feature, feature.replace("_", " ").title())

                def factor_label(feature: str) -> str:
                    value = patient.iloc[0][feature]
                    selected_value = (
                        f"{value:g}"
                        if isinstance(value, (int, float))
                        else str(value)
                    )
                    return f"{feature_name(feature)}: {selected_value}"

                def strength_label(contribution: float) -> str:
                    magnitude = abs(contribution)
                    if magnitude >= 0.5:
                        return "Strong"
                    if magnitude >= 0.2:
                        return "Moderate"
                    if magnitude >= 0.05:
                        return "Small"
                    return "Very small"

                st.markdown("#### What lowered the score")
                if lowering_factors.empty:
                    st.caption("No factors to show.")
                else:
                    st.markdown(
                        "\n".join(
                            f"- **{feature_name(row['Feature'])}**: "
                            f"{strength_label(row['Contribution'])}"
                            for _, row in lowering_factors.iterrows()
                        )
                    )

                st.markdown("#### What raised the score")
                if raising_factors.empty:
                    st.caption("No factors to show.")
                else:
                    st.markdown(
                        "\n".join(
                            f"- **{feature_name(row['Feature'])}**: "
                            f"{strength_label(row['Contribution'])}"
                            for _, row in raising_factors.iterrows()
                        )
                    )
                st.caption(
                    "Shows how the model scored this patient, not medical causes."
                )

                top_factors = pd.concat(
                    [
                        raising_factors.assign(Direction="Raises score"),
                        lowering_factors.assign(Direction="Lowers score"),
                    ]
                )
                with st.expander("Technical details", expanded=False):
                    st.caption(
                        "Contribution = logistic-regression coefficient multiplied "
                        "by transformed feature value. Contributions are relative "
                        "to the model's intercept baseline. Strength bands are "
                        "display choices, not clinical standards."
                    )
                    if not top_factors.empty:
                        top_factors["Factor"] = top_factors["Feature"].map(
                            factor_label
                        )
                        factor_chart = px.bar(
                            top_factors,
                            x="Contribution",
                            y="Factor",
                            orientation="h",
                            color="Direction",
                            color_discrete_map={
                                "Raises score": "#b91c1c",
                                "Lowers score": "#15803d",
                            },
                            labels={
                                "Contribution": (
                                    "Contribution to adverse-outcome log-odds"
                                ),
                                "Factor": "Factor (selected value)",
                            },
                            hover_data={
                                "Feature": False,
                                "Contribution": ":.3f",
                                "Direction": True,
                            },
                            text_auto=".3f",
                        )
                        factor_chart.update_traces(
                            textposition="auto",
                            textfont={"color": "#ffffff", "size": 14},
                        )
                        factor_chart.update_layout(
                            height=360,
                            margin={"t": 15, "b": 90},
                            legend={
                                "title": "Effect on score",
                                "orientation": "h",
                                "yanchor": "top",
                                "y": -0.3,
                                "xanchor": "center",
                                "x": 0.5,
                            },
                        )
                        factor_chart.add_vline(
                            x=0, line_color="#94a3b8", line_width=1
                        )
                        st.plotly_chart(
                            factor_chart,
                            width="stretch",
                            config={"displayModeBar": False},
                        )

                    if not zero_detail_rows.empty:
                        zero_details = "\n".join(
                            f"{factor_label(row['Feature'])}: "
                            f"{row['Coefficient']:+.6f} * "
                            f"{row['Transformed Value']:+.6f} = "
                            f"{row['Contribution']:+.6f} "
                            "(rounds to 0.000)"
                            for _, row in zero_detail_rows.iterrows()
                        )
                        st.markdown(
                            "**Values that round to zero** "
                            "(coefficient × transformed value):"
                        )
                        st.code(zero_details)


def render_model_performance() -> None:
    st.title("Model Performance")
    st.caption("Comparison metrics are read from the supplied model comparison file.")
    comparison = load_model_comparison().copy()
    metric_columns = ["Accuracy", "Precision", "Recall", "F1-Score"]
    comparison[metric_columns] = comparison[metric_columns].div(100)

    def highlight_selected(row: pd.Series) -> list[
        str]:
        style = (
            "background-color: #e6f4f1; color: #17252A; font-weight: 600"
            if row["Model"] == "Logistic Regression"
            else ""
        )
        return [style] * len(row)

    st.dataframe(
        comparison.style.apply(highlight_selected, axis=1).format(
            {metric: "{:.1%}" for metric in metric_columns}
        ),
        hide_index=True,
        width="stretch",
    )

    chart_data = comparison.melt(
        id_vars="Model", value_vars=metric_columns, var_name="Metric", value_name="Score"
    )
    model_colors = {
        "Logistic Regression": "#009688",
        "Random Forest": "#94a3b8",
        "SVM": "#f59e0b",
    }
    performance_chart = px.bar(
        chart_data,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        color_discrete_map=model_colors,
        category_orders={"Metric": metric_columns},
        labels={"Score": "Score", "Metric": "Metric"},
        title="Model comparison by metric",
        text_auto=".1%",
    )
    performance_chart.update_yaxes(tickformat=".0%", rangemode="tozero")
    performance_chart.update_layout(
        legend_title_text="Model", margin={"t": 60, "b": 35}, height=400
    )
    st.plotly_chart(performance_chart, width="stretch")

    winners = {
        metric: str(comparison.loc[comparison[metric].idxmax(), "Model"])
        for metric in metric_columns
    }
    st.info(
        f"{winners['Recall']} has the highest recall, while "
        f"{winners['Accuracy']} has the highest accuracy, "
        f"{winners['Precision']} has the highest precision, and "
        f"{winners['F1-Score']} has the highest F1-score. "
        "Logistic Regression is the selected prediction model."
    )


def main() -> None:
    source, cleaned = load_datasets()
    cleaned["gender"] = standardize_gender(cleaned["gender"])
    st.sidebar.caption(DISCLAIMER)
    pages = [
        st.Page(
            lambda: render_prediction(cleaned),
            title="Risk Prediction",
            url_path="risk-prediction",
            default=True,
        ),
        st.Page(
            lambda: render_analytics(source, cleaned),
            title="Analytics Dashboard",
            url_path="analytics-dashboard",
        ),
        st.Page(
            render_model_performance,
            title="Model Performance",
            url_path="model-performance",
        ),
    ]
    navigation = st.navigation(pages, position="sidebar")
    navigation.run()


if __name__ == "__main__":
    main()
