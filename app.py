
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="COVID-19 SDG 3 Dashboard",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 COVID-19 Regional Outbreak Forecasting")
st.subheader("Early Warning Surveillance System | SDG 3")
st.markdown(
    "An interactive dashboard for analysing COVID-19 trends, "
    "weather patterns and predicted regional outbreak risks in Malaysia."
)

# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

@st.cache_data
def load_data():

    master_file = next(
        Path(".").glob("sdg3_master_weekly_integrated*.csv")
    )

    prescriptive_file = next(
        Path(".").glob("sdg3_prescriptive_results*.csv")
    )

    master = pd.read_csv(master_file)
    risk = pd.read_csv(prescriptive_file)

    master["week_start"] = pd.to_datetime(master["week_start"])
    risk["week_start"] = pd.to_datetime(risk["week_start"])

    return master, risk


try:
    master, risk = load_data()
except Exception as e:
    st.error("Unable to load the datasets. Please check that both CSV files are uploaded.")
    st.exception(e)
    st.stop()

# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.header("Dashboard Filters")

states = sorted(master["state"].dropna().unique())

selected_states = st.sidebar.multiselect(
    "Select Region",
    states,
    default=states
)

min_date = master["week_start"].min().date()
max_date = master["week_start"].max().date()

selected_dates = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if len(selected_dates) == 2:
    start_date, end_date = selected_dates
else:
    start_date, end_date = min_date, max_date

filtered = master[
    (master["state"].isin(selected_states)) &
    (master["week_start"].dt.date >= start_date) &
    (master["week_start"].dt.date <= end_date)
].copy()

filtered_risk = risk[
    (risk["state"].isin(selected_states)) &
    (risk["week_start"].dt.date >= start_date) &
    (risk["week_start"].dt.date <= end_date)
].copy()

if filtered.empty:
    st.warning("No records found for the selected filters.")
    st.stop()

# --------------------------------------------------
# KPI CARDS
# --------------------------------------------------

st.header("📊 Overall Statistics")

total_cases = filtered["weekly_cases"].sum()
total_regions = filtered["state"].nunique()
average_cases = filtered["weekly_cases"].mean()
total_weeks = filtered["week_start"].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Weekly Cases", f"{total_cases:,.0f}")
col2.metric("Regions Selected", total_regions)
col3.metric("Average Weekly Cases", f"{average_cases:,.0f}")
col4.metric("Weeks Analysed", total_weeks)

st.divider()

# --------------------------------------------------
# DESCRIPTIVE ANALYTICS
# --------------------------------------------------

st.header("1. Descriptive Analytics")
st.write("Explore COVID-19 case trends across Malaysian regions.")

trend = (
    filtered.groupby("week_start", as_index=False)["weekly_cases"]
    .sum()
)

fig_trend = px.line(
    trend,
    x="week_start",
    y="weekly_cases",
    title="Weekly COVID-19 Cases Over Time",
    markers=True,
    labels={
        "week_start": "Week",
        "weekly_cases": "Weekly Cases"
    }
)

fig_trend.update_layout(hovermode="x unified")
st.plotly_chart(fig_trend, use_container_width=True)

regional_cases = (
    filtered.groupby("state", as_index=False)["weekly_cases"]
    .sum()
    .sort_values("weekly_cases", ascending=False)
)

fig_region = px.bar(
    regional_cases,
    x="state",
    y="weekly_cases",
    title="Total COVID-19 Cases by Region",
    labels={
        "state": "Region",
        "weekly_cases": "Total Weekly Cases"
    }
)

st.plotly_chart(fig_region, use_container_width=True)

# --------------------------------------------------
# DIAGNOSTIC ANALYTICS
# --------------------------------------------------

st.header("2. Diagnostic Analytics")
st.write(
    "Explore the relationship between weekly COVID-19 cases "
    "and environmental conditions."
)

weather_options = {
    "Temperature (°C)": "temperature_mean_c",
    "Relative Humidity (%)": "relative_humidity_mean_pct",
    "Rainfall (mm)": "rainfall_sum_mm"
}

selected_weather = st.selectbox(
    "Select Weather Variable",
    list(weather_options.keys())
)

weather_column = weather_options[selected_weather]

fig_scatter = px.scatter(
    filtered,
    x=weather_column,
    y="weekly_cases",
    color="state",
    opacity=0.6,
    title=f"Weekly COVID-19 Cases vs {selected_weather}",
    labels={
        weather_column: selected_weather,
        "weekly_cases": "Weekly COVID-19 Cases",
        "state": "Region"
    }
)

st.plotly_chart(fig_scatter, use_container_width=True)

# Correlation analysis
correlation_columns = [
    "weekly_cases",
    "temperature_mean_c",
    "relative_humidity_mean_pct",
    "rainfall_sum_mm"
]

correlation = filtered[correlation_columns].corr()

fig_corr = px.imshow(
    correlation,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1,
    zmax=1,
    title="Correlation Heatmap"
)

st.plotly_chart(fig_corr, use_container_width=True)

st.caption(
    "Correlation indicates statistical association, not causation."
)

# --------------------------------------------------
# PREDICTIVE ANALYTICS
# --------------------------------------------------

st.header("3. Predictive Analytics")
st.write(
    "The Random Forest model predicts whether COVID-19 cases "
    "may increase in the following week."
)

if "next_week_increase" in filtered.columns:

    target_counts = (
        filtered["next_week_increase"]
        .value_counts()
        .rename(index={0: "No Increase", 1: "Increase"})
        .reset_index()
    )

    target_counts.columns = ["Prediction Outcome", "Records"]

    fig_prediction = px.bar(
        target_counts,
        x="Prediction Outcome",
        y="Records",
        color="Prediction Outcome",
        title="Next-Week Case Increase Distribution"
    )

    st.plotly_chart(fig_prediction, use_container_width=True)

else:
    st.info(
        "The next-week prediction target is not available "
        "in the integrated dataset."
    )

# --------------------------------------------------
# PRESCRIPTIVE ANALYTICS
# --------------------------------------------------

st.header("4. Prescriptive Analytics")
st.write(
    "Risk categories and recommended actions based on "
    "the Random Forest predicted probabilities."
)

if not filtered_risk.empty:

    risk_counts = (
        filtered_risk["risk_level"]
        .value_counts()
        .reindex(
            ["Low Risk", "Moderate Risk", "High Risk"],
            fill_value=0
        )
        .reset_index()
    )

    risk_counts.columns = ["Risk Level", "Records"]

    fig_risk = px.bar(
        risk_counts,
        x="Risk Level",
        y="Records",
        color="Risk Level",
        title="Predicted COVID-19 Risk Distribution",
        color_discrete_map={
            "Low Risk": "green",
            "Moderate Risk": "orange",
            "High Risk": "red"
        }
    )

    st.plotly_chart(fig_risk, use_container_width=True)

    st.subheader("Regional Risk Alerts")

    st.dataframe(
        filtered_risk[
            [
                "state",
                "week_start",
                "weekly_cases",
                "predicted_probability",
                "risk_level",
                "recommendation"
            ]
        ].sort_values(
            "predicted_probability",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("No risk records are available for the selected filters.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    **Project:** COVID-19 Regional Outbreak Forecasting and Early Warning Surveillance System

    **SDG Alignment:** SDG 3 – Good Health and Well-Being

    **Method:** Descriptive, Diagnostic, Predictive and Prescriptive Analytics

    **Predictive Model:** Random Forest Classifier

    *Risk thresholds are project-defined decision-support categories,
    not official Ministry of Health alert thresholds.*
    """
)
