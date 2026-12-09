import os
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure src/ is importable on both local Windows and Streamlit Cloud Linux
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "src"))

from preprocess import FEATURE_COLUMNS, ZERO_INVALID_COLS

# --- Page Configuration ---
st.set_page_config(
    page_title="GlucoGuard | Diabetes Risk Analytics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Dashboard Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.25rem;
    }
    .risk-banner-high {
        background-color: #fef2f2;
        border-left: 5px solid #dc2626;
        color: #991b1b;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        font-weight: 600;
    }
    .risk-banner-low {
        background-color: #f0fdf4;
        border-left: 5px solid #16a34a;
        color: #166534;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, "models", "diabetes_pipeline.joblib")
    return joblib.load(model_path)


@st.cache_data
def load_dataset():
    data_path = os.path.join(BASE_DIR, "data", "diabetes.csv")
    return pd.read_csv(data_path)


model = load_model()
df = load_dataset()

# --- Sidebar: Patient Clinical Inputs ---
st.sidebar.title("🩺 Patient Parameters")
st.sidebar.caption("Adjust clinical metrics or load a sample profile:")

col_p1, col_p2 = st.sidebar.columns(2)
if col_p1.button("Healthy Sample", use_container_width=True):
    st.session_state.update({
        "Pregnancies": 1, "Glucose": 95, "BloodPressure": 70,
        "SkinThickness": 22, "Insulin": 85, "BMI": 23.4,
        "DiabetesPedigreeFunction": 0.25, "Age": 28
    })
if col_p2.button("High-Risk Sample", use_container_width=True):
    st.session_state.update({
        "Pregnancies": 5, "Glucose": 168, "BloodPressure": 84,
        "SkinThickness": 35, "Insulin": 190, "BMI": 35.8,
        "DiabetesPedigreeFunction": 0.78, "Age": 52
    })

st.sidebar.divider()

pregnancies = st.sidebar.slider("Pregnancies", 0, 17, st.session_state.get("Pregnancies", 2))
glucose = st.sidebar.slider("Plasma Glucose (mg/dL)", 40, 220, st.session_state.get("Glucose", 132))
blood_pressure = st.sidebar.slider("Diastolic Blood Pressure (mm Hg)", 30, 130, st.session_state.get("BloodPressure", 74))
skin_thickness = st.sidebar.slider("Triceps Skinfold Thickness (mm)", 5, 99, st.session_state.get("SkinThickness", 28))
insulin = st.sidebar.slider("2-Hour Serum Insulin (mu U/ml)", 0, 850, st.session_state.get("Insulin", 110))
bmi = st.sidebar.number_input("Body Mass Index (BMI)", 14.0, 67.0, float(st.session_state.get("BMI", 31.2)), step=0.1)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", 0.05, 2.50, float(st.session_state.get("DiabetesPedigreeFunction", 0.47)), step=0.01)
age = st.sidebar.slider("Age (years)", 21, 85, st.session_state.get("Age", 41))

# --- Header ---
st.title("GlucoGuard — Diabetes Risk Classification Dashboard")
st.markdown("End-to-end clinical risk screening powered by a **Random Forest** pipeline trained on the Pima Indians Diabetes dataset.")

tab_predict, tab_insights, tab_data = st.tabs(["📊 Risk Assessment", "🧠 Model & Feature Insights", "📁 Dataset Explorer"])

# --- Tab 1: Live Prediction Dashboard ---
with tab_predict:
    input_df = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }])

    processed_df = input_df.copy()
    processed_df[ZERO_INVALID_COLS] = processed_df[ZERO_INVALID_COLS].replace(0, np.nan)

    prob = float(model.predict_proba(processed_df)[0][1])
    prob_pct = prob * 100
    is_high_risk = prob >= 0.50

    # Top Clinical Status Cards
    m1, m2, m3, m4 = st.columns(4)
    glucose_status = "Normal" if glucose < 140 else ("Prediabetic Range" if glucose < 200 else "Elevated")
    bmi_status = "Normal" if bmi < 25 else ("Overweight" if bmi < 30 else "Obese")
    bp_status = "Normal" if blood_pressure < 80 else "Elevated"

    m1.metric("Predicted Risk", f"{prob_pct:.1f}%", delta="Above Threshold" if is_high_risk else "Below Threshold", delta_color="inverse")
    m2.metric("Glucose Level", f"{glucose} mg/dL", glucose_status)
    m3.metric("BMI Index", f"{bmi:.1f}", bmi_status)
    m4.metric("Blood Pressure", f"{blood_pressure} mm Hg", bp_status)

    st.divider()

    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 44}},
            title={"text": "Estimated Diabetes Probability", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#dc2626" if is_high_risk else "#16a34a"},
                "steps": [
                    {"range": [0, 35], "color": "#dcfce7"},
                    {"range": [35, 50], "color": "#fef9c3"},
                    {"range": [50, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#1e293b", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        ))
        fig_gauge.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_right:
        st.subheader("Clinical Screening Summary")
        if is_high_risk:
            st.markdown(
                f'<div class="risk-banner-high">⚠️ High Risk Detected ({prob_pct:.1f}% probability). '
                "Clinical indicators exceed the 50% decision boundary. Recommend HbA1c / fasting plasma glucose follow-up.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="risk-banner-low">✅ Low Risk Profile ({prob_pct:.1f}% probability). '
                "Current clinical indicators fall below the high-risk threshold.</div>",
                unsafe_allow_html=True,
            )

        st.markdown("#### Patient Input vs. Dataset Median")
        medians = df[FEATURE_COLUMNS].replace(0, np.nan).median()
        comparison = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Patient": [input_df[c].iloc[0] for c in FEATURE_COLUMNS],
            "Population Median": [round(medians[c], 2) for c in FEATURE_COLUMNS],
        })
        st.dataframe(comparison, hide_index=True, use_container_width=True)

# --- Tab 2: Feature Importance & Pipeline Architecture ---
with tab_insights:
    st.subheader("Global Feature Importance (Random Forest)")
    rf_model = model.named_steps["classifier"]
    importances = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Importance": rf_model.feature_importances_,
    }).sort_values("Importance", ascending=True)

    fig_imp = go.Figure(go.Bar(
        x=importances["Importance"],
        y=importances["Feature"],
        orientation="h",
        marker_color="#2563eb",
    ))
    fig_imp.update_layout(
        height=380,
        xaxis_title="Relative Gini Importance",
        margin=dict(l=20, r=20, t=20, b=40),
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.info(
        "**Preprocessing Pipeline:** Impossible zero-entries in `Glucose`, `BloodPressure`, `SkinThickness`, "
        "`Insulin`, and `BMI` are converted to `NaN`, imputed using training-fold medians (`SimpleImputer`), "
        "standardized (`StandardScaler`), and passed to a balanced 200-tree `RandomForestClassifier`."
    )

# --- Tab 3: Dataset Explorer ---
with tab_data:
    st.subheader("Pima Indians Diabetes Dataset Preview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Patient Records", len(df))
    c2.metric("Positive Cases (Outcome = 1)", int(df["Outcome"].sum()))
    c3.metric("Positive Prevalence", f"{df['Outcome'].mean() * 100:.1f}%")
    st.dataframe(df.head(50), use_container_width=True)