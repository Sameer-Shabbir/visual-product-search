"""How should the app react to products we don't sell (caps, socks, wallets ...)?

The classifier always picks one of its 10 types, even for a cap. This script compares
the "match score" (mean cosine similarity to the 5 nearest catalogue items) for
  - the 1,100 test images (types we sell), and
  - 5 random images from each of 10 types we don't sell,
to choose the threshold used by the web app.

Needs the full Kaggle images folder at data/images/.   Run:  python notebooks/out_of_scope_check.py
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "model_api"))
import features as F  # noqa: E402

IMG = os.path.join(ROOT, "data", "images")
b = joblib.load(os.path.join(ROOT, "model_api", "model.joblib"))
V = b["catalogue_vectors"] / np.linalg.norm(b["catalogue_vectors"], axis=1, keepdims=True)


def scores(ids):
    X = np.vstack([F.extract(os.path.join(IMG, f"{i}.jpg")) for i in ids])
    E = b["embedder"].transform(X)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    return np.sort(E @ V.T, axis=1)[:, -5:].mean(axis=1), b["classifier"].predict_proba(X).max(axis=1)


# images of types we sell - same test split as the notebook
d = pd.read_csv(os.path.join(ROOT, "data", "styles_cleaned.csv"))
y = d["articleType"].map({t: i for i, t in enumerate(b["labels"])})
_, test_idx = train_test_split(np.arange(len(d)), test_size=0.2, stratify=y, random_state=42)
in_score, in_conf = scores(d["id"].iloc[test_idx])

# images of types we don't sell
raw = pd.read_csv(os.path.join(ROOT, "data", "styles.csv"), on_bad_lines="skip")
other = ["Caps", "Sunglasses", "Belts", "Wallets", "Kurtas", "Flip Flops", "Socks", "Shorts",
         "Dresses", "Perfume and Body Mist"]
out_ids = pd.concat([raw[raw["articleType"] == t].sample(5, random_state=1) for t in other])["id"]
out_score, out_conf = scores(out_ids)

print(f"classifier confidence - sold: median {np.median(in_conf):.2f} | not sold: median {np.median(out_conf):.2f}")
print("threshold | sold items wrongly rejected | not-sold items caught")
for t in [0.40, 0.45, 0.50, 0.55, 0.60]:
    print(f"   {t:.2f}   |          {np.mean(in_score < t):6.1%}          |       {np.mean(out_score < t):6.1%}")
