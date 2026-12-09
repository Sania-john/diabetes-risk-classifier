import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

ZERO_INVALID_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_and_clean_data(csv_path: str):
    """Load raw CSV and replace invalid clinical zeros with NaN."""
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLUMNS].copy()
    y = df["Outcome"].copy()

    X[ZERO_INVALID_COLS] = X[ZERO_INVALID_COLS].replace(0, np.nan)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create median-imputation and standard-scaling pipeline."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, FEATURE_COLUMNS),
    ])