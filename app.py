"""
Rising Waters — Flask Web Application
=======================================
A Machine Learning Approach to Flood Prediction.
Serves the prediction interface and loads the trained model.
"""

import os
import numpy as np
import joblib
from flask import Flask, render_template, request, flash, redirect, url_for

# ── App Configuration ────────────────────────────────────────────────────

app = Flask(__name__)
app.secret_key = "rising-waters-flood-prediction-2026"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "models", "metadata.pkl")

# ── Load Model & Scaler ─────────────────────────────────────────────────

model = None
scaler = None
metadata = None

def load_model():
    """Load the trained model, scaler, and metadata."""
    global model, scaler, metadata
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        metadata = joblib.load(METADATA_PATH)
        print(f"✅ Model loaded: {metadata.get('best_model', 'Unknown')}")
        print(f"   Accuracy: {metadata.get('accuracy', 0) * 100:.2f}%")
        print(f"   Features: {metadata.get('features', [])}")
    except FileNotFoundError as e:
        print(f"⚠️  Model files not found: {e}")
        print("   Please run src/train_model.py first.")
    except Exception as e:
        print(f"❌ Error loading model: {e}")

load_model()

# ── Feature Configuration ────────────────────────────────────────────────

FEATURE_NAMES = [
    "AnnualRainfall", "MonsoonRainfall", "WinterRainfall", "SpringRainfall",
    "CloudCover", "Temperature", "Humidity", "RiverDischarge",
    "WaterLevel", "Elevation"
]

FEATURE_FORM_KEYS = [
    "annual_rainfall", "monsoon_rainfall", "winter_rainfall", "spring_rainfall",
    "cloud_cover", "temperature", "humidity", "river_discharge",
    "water_level", "elevation"
]

# ── Routes ───────────────────────────────────────────────────────────────

@app.route("/")
def home():
    """Home page — Dashboard with project overview."""
    accuracy = "N/A"
    n_features = len(FEATURE_NAMES)

    if metadata:
        accuracy = f"{metadata.get('accuracy', 0) * 100:.2f}"

    return render_template("home.html", accuracy=accuracy, n_features=n_features)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Prediction page — Form input and result display."""
    if request.method == "GET":
        return render_template("predict.html")

    # ── Process POST ─────────────────────────────────────────────────
    if model is None or scaler is None:
        flash("Model not loaded. Please train the model first (run src/train_model.py).", "error")
        return redirect(url_for("predict"))

    try:
        # Extract and validate inputs
        inputs = {}
        features = []

        for form_key, feature_name in zip(FEATURE_FORM_KEYS, FEATURE_NAMES):
            value = request.form.get(form_key)
            if value is None or value.strip() == "":
                flash(f"Please provide a value for {feature_name}.", "error")
                return redirect(url_for("predict"))

            try:
                val = float(value)
            except ValueError:
                flash(f"Invalid value for {feature_name}: {value}", "error")
                return redirect(url_for("predict"))

            inputs[form_key] = val
            features.append(val)

        # Scale features
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)

        # Predict
        prediction = model.predict(features_scaled)[0]

        # Get probability if available
        confidence = 50.0  # default
        try:
            probas = model.predict_proba(features_scaled)[0]
            if prediction == 1:
                confidence = round(probas[1] * 100, 1)
            else:
                confidence = round(probas[0] * 100, 1)
        except Exception:
            pass

        # Render result
        if prediction == 1:
            return render_template("result_flood.html",
                                   inputs=inputs, confidence=confidence)
        else:
            return render_template("result_no_flood.html",
                                   inputs=inputs, confidence=confidence)

    except Exception as e:
        flash(f"Prediction error: {str(e)}", "error")
        return redirect(url_for("predict"))


@app.route("/about")
def about():
    """About page — Project info and model comparison."""
    features = FEATURE_NAMES
    model_results = {}
    best_model_name = "N/A"

    if metadata:
        model_results = metadata.get("all_results", {})
        best_model_name = metadata.get("best_model", "N/A")

    return render_template("about.html",
                           features=features,
                           model_results=model_results,
                           best_model=best_model_name)


# ── Error Handlers ───────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    flash("Page not found.", "error")
    return redirect(url_for("home"))


@app.errorhandler(500)
def server_error(e):
    flash("An internal error occurred. Please try again.", "error")
    return redirect(url_for("home"))


# ── Run ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
