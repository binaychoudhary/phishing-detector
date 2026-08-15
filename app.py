"""
app.py
-------
Main Flask application for the AI-Driven Phishing Email Detection project.

Routes:
    /            -> Home page
    /about       -> About page
    /detector    -> Email detector page (GET form + POST analysis)
    /performance -> Model performance / comparison page
    /download-report/<filename> -> Download a generated PDF report
"""

import os
import json
import pickle
from datetime import datetime

from flask import (
    Flask, render_template, request, send_from_directory, jsonify
)

from utils.preprocessing import clean_text, extract_suspicious_keywords
from utils.report_generator import generate_pdf_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load trained model + vectorizer once at startup
# ---------------------------------------------------------------------------
model = None
vectorizer = None

if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
else:
    print("WARNING: model.pkl / vectorizer.pkl not found. "
          "Run `python train_models.py` first.")


def get_recommendation(prediction, confidence):
    if prediction == 1:
        if confidence >= 90:
            return ("This email shows strong indicators of phishing. Do NOT click any "
                    "links or provide personal information. Report and delete this email.")
        return ("This email shows several suspicious patterns. Verify the sender through "
                "an official channel before taking any action.")
    else:
        if confidence >= 90:
            return "This email appears legitimate based on its content and structure."
        return ("This email appears mostly legitimate, but exercise normal caution with "
                "any links or attachments.")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/detector", methods=["GET", "POST"])
def detector():
    result = None

    if request.method == "POST":
        email_text = request.form.get("email_text", "").strip()

        if email_text and model is not None and vectorizer is not None:
            cleaned = clean_text(email_text)
            features = vectorizer.transform([cleaned])

            pred = int(model.predict(features)[0])

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(features)[0]
                confidence = float(max(proba) * 100)
            else:
                confidence = 85.0  # fallback if model has no predict_proba

            suspicious_keywords = extract_suspicious_keywords(email_text)
            recommendation = get_recommendation(pred, confidence)

            report_path = generate_pdf_report(
                email_text=email_text,
                prediction=pred,
                confidence=confidence,
                suspicious_keywords=suspicious_keywords,
                recommendation=recommendation,
            )
            report_filename = os.path.basename(report_path)

            result = {
                "prediction": "Phishing" if pred == 1 else "Legitimate",
                "is_phishing": pred == 1,
                "confidence": round(confidence, 2),
                "suspicious_keywords": suspicious_keywords,
                "recommendation": recommendation,
                "report_filename": report_filename,
                "timestamp": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            }
        elif not email_text:
            result = {"error": "Please paste an email to analyze."}
        else:
            result = {"error": "Model not found. Please run train_models.py first."}

    return render_template("detector.html", result=result)


@app.route("/performance")
def performance():
    metrics = None
    best_model = None

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            data = json.load(f)
            metrics = data.get("results")
            best_model = data.get("best_model")

    return render_template("performance.html", metrics=metrics, best_model=best_model)


@app.route("/download-report/<filename>")
def download_report(filename):
    return send_from_directory(REPORTS_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
