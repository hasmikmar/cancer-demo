import json
import os

import joblib
import numpy as np
import sklearn
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

with open("model_meta.json", encoding="utf-8") as f:
    META = json.load(f)

if sklearn.__version__ != META["sklearn_version"]:
    print(f"WARNING: trained with scikit-learn {META['sklearn_version']}, "
          f"running {sklearn.__version__}")

MODEL = joblib.load("model.joblib")


@app.context_processor
def inject_accuracy():
    return {"accuracy": META["accuracy"]}

FEATURES = META["features"]


def run_model(values):
    x = np.array(values, dtype=float).reshape(1, -1)
    proba = MODEL.predict_proba(x)[0]
    label = int(MODEL.predict(x)[0])
    return {
        "label": META["classes"][str(label)],
        "benign": round(float(proba[1]) * 100, 1),
        "malignant": round(float(proba[0]) * 100, 1),
    }


@app.get("/")
def home():
    return render_template("index.html", features=FEATURES, values={}, result=None,
                           warnings=[], error=None)


@app.post("/predict")
def predict_form():
    values, warnings = [], []
    for ft in FEATURES:
        raw = request.form.get(ft["key"], "").strip().replace(",", ".")
        try:
            v = float(raw)
        except ValueError:
            return render_template(
                "index.html", features=FEATURES, values=request.form, result=None,
                warnings=[], error=f"Please enter a number for {ft['label_en']} / "
                                   f"Խնդրում ենք մուտքագրել թիվ՝ {ft['label_hy']}"), 400
        if not (ft["min"] <= v <= ft["max"]):
            warnings.append(ft["label_en"])
        values.append(v)
    return render_template("index.html", features=FEATURES, values=request.form,
                           result=run_model(values), warnings=warnings, error=None)


@app.post("/api/predict")
def predict_api():
    """JSON: {"f0": 19.3, "f1": 650, ...} using the keys listed at /api/features."""
    body = request.get_json(silent=True) or {}
    try:
        values = [float(body[ft["key"]]) for ft in FEATURES]
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Send all keys from /api/features as numbers"), 400
    return jsonify(run_model(values))


@app.get("/api/features")
def features():
    return jsonify([{k: ft[k] for k in ("key", "label_en", "min", "max")} for ft in FEATURES])


@app.get("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=True)
