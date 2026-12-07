"""Basic tests for the model API and the web app.  Run from the project root:  pytest -q"""
import io
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model_api"))
sys.path.insert(0, os.path.join(ROOT, "web_app"))

import api      # noqa: E402
import app as web   # noqa: E402

KEY = {"X-API-Key": api.API_KEY}
SAMPLE = os.path.join(ROOT, "web_app", "static", "catalogue",
                      f"{api.catalogue.at[0, 'id']}.jpg")


@pytest.fixture
def api_client():
    return api.app.test_client()


@pytest.fixture
def web_client(tmp_path, api_client, monkeypatch):
    web.app.config.update(TESTING=True, DATABASE=str(tmp_path / "test.db"))
    web.init_db()

    # send the web app's API calls to the API test client instead of the network
    def fake_post(url, headers, files, data, timeout):
        name, stream, mime = files["image"]
        r = api_client.post("/api/predict", headers=headers,
                            data={**data, "image": (stream, name)})
        return types.SimpleNamespace(json=r.get_json, raise_for_status=lambda: None)
    monkeypatch.setattr(web.requests, "post", fake_post)
    return web.app.test_client()


def image_bytes():
    with open(SAMPLE, "rb") as f:
        return f.read()


# ---- API ----
def test_health(api_client):
    assert api_client.get("/api/health").get_json()["status"] == "ok"


def test_predict_needs_key(api_client):
    r = api_client.post("/api/predict", data={"image": (io.BytesIO(image_bytes()), "a.jpg")})
    assert r.status_code == 401


def test_predict_rejects_non_image(api_client):
    r = api_client.post("/api/predict", headers=KEY,
                        data={"image": (io.BytesIO(b"not an image"), "a.jpg")})
    assert r.status_code == 400


def test_predict_returns_five_items(api_client):
    r = api_client.post("/api/predict", headers=KEY,
                        data={"image": (io.BytesIO(image_bytes()), "a.jpg")})
    body = r.get_json()
    assert r.status_code == 200
    assert body["category"] in api.bundle["labels"]
    assert 0 <= body["confidence"] <= 1
    assert len(body["recommendations"]) == 5


def test_category_filter(api_client):
    r = api_client.post("/api/predict", headers=KEY,
                        data={"image": (io.BytesIO(image_bytes()), "a.jpg"), "category": "Watches"})
    assert all(item["type"] == "Watches" for item in r.get_json()["recommendations"])


# ---- web app ----
def register_and_login(c):
    c.post("/register", data={"username": "tester", "password": "password123"})
    c.post("/login", data={"username": "tester", "password": "password123"})


def test_search_requires_login(web_client):
    r = web_client.get("/")
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_short_password_rejected(web_client):
    r = web_client.post("/register", data={"username": "abc", "password": "short"}, follow_redirects=True)
    assert b"8+ characters" in r.data


def test_wrong_file_type_rejected(web_client):
    register_and_login(web_client)
    r = web_client.post("/search", data={"photo": (io.BytesIO(b"x"), "notes.txt")}, follow_redirects=True)
    assert b"Only JPG and PNG" in r.data


def test_full_search_flow(web_client):
    register_and_login(web_client)
    r = web_client.post("/search", data={"photo": (io.BytesIO(image_bytes()), "photo.jpg")})
    assert r.status_code == 200
    assert b"Match" in r.data
    assert b"Confidence" in web_client.get("/history").data


CAP = os.path.join(ROOT, "tests", "fixtures", "cap_1656.jpg")   # caps are not a type we sell


def test_api_returns_match_score(api_client):
    r = api_client.post("/api/predict", headers=KEY,
                        data={"image": (io.BytesIO(image_bytes()), "a.jpg")})
    assert r.get_json()["match_score"] >= web.MATCH_THRESHOLD


def test_unsupported_product_is_not_matched(web_client):
    register_and_login(web_client)
    with open(CAP, "rb") as f:
        r = web_client.post("/search", data={"photo": (io.BytesIO(f.read()), "cap.jpg")})
    assert b"don&#39;t seem to sell" in r.data or b"don't seem to sell" in r.data
    assert b"Not recognised" in web_client.get("/history").data
