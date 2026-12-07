# StyleMatch – visual search for a fashion store

Upload a photo of a fashion item and get the five closest matching products from the store's catalogue.

An image is turned into colour (HSV histogram) and shape (HOG) features, classified into one of ten product
types by an SVM, and matched against the catalogue with a cosine-similarity search. A Flask web app handles
login, uploads and business rules, and talks to the model through a separate REST API.

![results page](figures/screenshots/results_shoes.png)

## Results

Three models were tuned with GridSearchCV and stratified 5-fold cross-validation, then tested on a 20% hold-out set.

| Model | Test accuracy | Macro F1 | ROC AUC |
|---|---|---|---|
| KNN | 0.899 | 0.898 | 0.988 |
| **SVM (deployed)** | **0.924** | **0.924** | **0.995** |
| Random Forest | 0.904 | 0.903 | 0.992 |

Similarity search: 86% of the top-5 recommendations are the same product type as the query.

Photos of products the store doesn't sell (e.g. a cap) are caught by a match-score check – see
`notebooks/out_of_scope_check.py` for how the 0.5 threshold was chosen.

## Project structure

```
data/            styles.csv (original metadata) and styles_cleaned.csv (processed)
notebooks/       model_development.ipynb – cleaning, EDA, training, evaluation
model_api/       features.py (shared feature extraction), api.py (REST API), model.joblib
web_app/         app.py (Flask storefront), templates/, static/ (incl. catalogue images)
tests/           pytest tests for the API and the web app
figures/         plots and result tables used in the report
```

## Dataset

Fashion Product Images (Small) – Aggarwal (2019), Kaggle:
https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

The images aren't in this repo (≈600 MB). To re-run the notebook, download the dataset and put the
`images/` folder at `data/images/`. The app itself runs without it – it only needs `model.joblib` and the
1,500 catalogue images already in `web_app/static/catalogue/`.

## Running it

```bash
pip install -r requirements.txt

# terminal 1 – model API on http://127.0.0.1:5001
cd model_api && python api.py

# terminal 2 – web app on http://127.0.0.1:5000
cd web_app && python app.py
```

Open http://127.0.0.1:5000, register an account and upload a photo of a T-shirt, shirt, top, jeans,
casual shoes, sports shoes, heels, handbag, backpack or watch.

The API key and Flask secret can be set with the `MODEL_API_KEY` and `SECRET_KEY` environment variables
(defaults are for local development only).

### API

`POST /api/predict` – form field `image`, optional `top_k`, `category`, `gender`; header `X-API-Key`.

```bash
curl -H "X-API-Key: dev-key-change-me" -F image=@shoe.jpg http://127.0.0.1:5001/api/predict
```

`GET /api/health` – status, model name and catalogue size.

## Speed

With the API running: `python model_api/benchmark.py` – median response about 8 ms per image.

## Tests

```bash
pytest -q
```
