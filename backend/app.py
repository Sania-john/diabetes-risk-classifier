import os
import sys
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

# Allow importing constants from src/
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(BASE_DIR, "src"))

from preprocess import FEATURE_COLUMNS, ZERO_INVALID_COLS

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "frontend"))
MODEL_PATH = os.path.join(BASE_DIR, "models", "diabetes_pipeline.joblib")
model = joblib.load(MODEL_PATH)


@app.route("/")
def serve_frontend():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    input_df = pd.DataFrame([{col: float(data[col]) for col in FEATURE_COLUMNS}])
    input_df[ZERO_INVALID_COLS] = input_df[ZERO_INVALID_COLS].replace(0, np.nan)

    probability = float(model.predict_proba(input_df)[0][1])
    risk_level = "High Risk" if probability >= 0.5 else "Low Risk"

    return jsonify({
        "prediction": int(probability >= 0.5),
        "risk_level": risk_level,
        "probability_percent": round(probability * 100, 2),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)