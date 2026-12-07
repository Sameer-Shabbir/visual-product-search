"""Model API - wraps the trained classifier and similarity search behind a small REST API.

Run:  python api.py   (listens on http://127.0.0.1:5001)
"""
import os
import joblib
import numpy as np
from flask import Flask, jsonify, request
from PIL import UnidentifiedImageError

import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
API_KEY = os.environ.get("MODEL_API_KEY", "dev-key-change-me")

app = Flask(__name__)
bundle = joblib.load(os.path.join(HERE, "model.joblib"))
catalogue = bundle["catalogue"]


def similarities(x):
    """Cosine similarity between the query and every catalogue item."""
    q = bundle["embedder"].transform(x)[0]
    vecs = bundle["catalogue_vectors"]
    return vecs @ q / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(q) + 1e-9)


def similar_items(sims, top_k, category=None, gender=None):
    """Top matches, with optional category / gender filters."""

    mask = np.ones(len(catalogue), dtype=bool)
    if category:
        mask &= (catalogue["articleType"] == category).to_numpy()
    if gender:
        mask &= catalogue["gender"].isin([gender, "Unisex"]).to_numpy()

    order = [i for i in np.argsort(-sims) if mask[i]][:top_k]
    return [{
        "id": int(catalogue.at[i, "id"]),
        "name": catalogue.at[i, "productDisplayName"],
        "type": catalogue.at[i, "articleType"],
        "colour": catalogue.at[i, "baseColour"],
        "gender": catalogue.at[i, "gender"],
        "similarity": round(float(sims[i]), 3),
    } for i in order]


@app.before_request
def check_key():
    if request.endpoint != "health" and request.headers.get("X-API-Key") != API_KEY:
        return jsonify(error="missing or invalid API key"), 401


@app.get("/api/health")
def health():
    return jsonify(status="ok", model=bundle["model_name"], catalogue_size=len(catalogue))


@app.post("/api/predict")
def predict():
    if "image" not in request.files:
        return jsonify(error="no image sent - use the 'image' form field"), 400
    try:
        x = F.extract(request.files["image"]).reshape(1, -1)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="file is not a readable image"), 400

    top_k = min(max(int(request.form.get("top_k", 5)), 1), 10)
    probs = bundle["classifier"].predict_proba(x)[0]
    ranked = np.argsort(-probs)
    labels = bundle["labels"]

    sims = similarities(x)
    # how close the photo is to its 5 nearest catalogue items (any category) -
    # low values suggest a product type the store doesn't sell
    match_score = float(np.sort(sims)[-5:].mean())

    return jsonify(
        model=bundle["model_name"],
        category=labels[ranked[0]],
        confidence=round(float(probs[ranked[0]]), 3),
        match_score=round(match_score, 3),
        top3=[{"category": labels[i], "probability": round(float(probs[i]), 3)} for i in ranked[:3]],
        recommendations=similar_items(sims, top_k,
                                      category=request.form.get("category") or None,
                                      gender=request.form.get("gender") or None),
    )


if __name__ == "__main__":
    app.run(port=5001, debug=False)
