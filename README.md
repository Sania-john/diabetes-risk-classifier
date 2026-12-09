# 🩺 GlucoGuard — Diabetes Risk Classification Dashboard

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://<YOUR_STREAMLIT_APP_URL>.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-orange?logo=scikit-learn&logoColor=white)

An end-to-end Machine Learning web application that predicts Type 2 diabetes risk from clinical indicators. Built with a modular **scikit-learn** preprocessing and Random Forest pipeline, paired with an interactive **Streamlit + Plotly** analytics dashboard.

---

## Key Features
- **Clinical Data Cleaning Pipeline:** Detects biologically invalid zero entries (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`), converts them to `NaN`, and imputes training-fold medians without data leakage.
- **Interactive Risk Screening:** Real-time probability gauge, clinical threshold alerts, and quick-load patient profiles (*Healthy Sample* vs. *High-Risk Sample*).
- **Population Benchmarking:** Compares individual patient metrics directly against dataset medians.
- **Model Explainability:** Visualizes global Gini feature importance alongside an interactive dataset explorer.

---

## Project Structure
```text
diabetes-risk-classifier/
├── data/
│   └── diabetes.csv              # Pima Indians Diabetes dataset (768 records)
├── models/
│   └── diabetes_pipeline.joblib  # Serialized preprocessing + Random Forest pipeline
├── src/
│   ├── __init__.py
│   ├── preprocess.py             # Missing-value handling, imputation & scaling
│   └── train.py                  # Model training, evaluation & artifact export
├── streamlit_app.py              # Interactive Streamlit dashboard (Cloud entrypoint)
├── requirements.txt              # Project dependencies
├── .gitignore
└── README.md
Built by Sania-john.
