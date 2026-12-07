"""Storefront web app - login, upload a photo, see matching products.

Talks to the model only through the Model API (see ../model_api/api.py).
Run:  python app.py   (http://127.0.0.1:5000) - start the API first.
"""
import base64
import io
import os
import sqlite3
from functools import wraps

import requests
from flask import Flask, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

HERE = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY", "change-this-in-production"),
    DATABASE=os.path.join(HERE, "store.db"),
    MODEL_API_URL=os.environ.get("MODEL_API_URL", "http://127.0.0.1:5001/api/predict"),
    MODEL_API_KEY=os.environ.get("MODEL_API_KEY", "dev-key-change-me"),
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,      # business rule: uploads up to 5 MB
)

ALLOWED = {"jpg", "jpeg", "png"}
CONFIDENCE_THRESHOLD = 0.5   # below this we don't trust the predicted category
MATCH_THRESHOLD = 0.5        # below this the photo probably isn't a product type we sell
SUPPORTED = ["T-shirts", "shirts", "tops", "jeans", "casual shoes", "sports shoes",
             "heels", "handbags", "backpacks", "watches"]
GENDERS = ["Men", "Women", "Boys", "Girls"]


# ---------- database ----------
def db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    conn = g.pop("db", None)
    if conn:
        conn.close()


def init_db():
    with app.app_context():
        db().executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS searches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                predicted TEXT, confidence REAL,
                created TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        """)


# ---------- authentication ----------
def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        if len(username) < 3 or len(password) < 8:
            flash("Username needs 3+ characters and password 8+ characters.")
        else:
            try:
                db().execute("INSERT INTO users (username, password_hash) VALUES (?, ?)",
                             (username, generate_password_hash(password)))
                db().commit()
                flash("Account created - please log in.")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That username is taken.")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = db().execute("SELECT * FROM users WHERE username = ?",
                            (request.form["username"].strip(),)).fetchone()
        if user and check_password_hash(user["password_hash"], request.form["password"]):
            session.clear()
            session["user_id"], session["username"] = user["id"], user["username"]
            return redirect(url_for("index"))
        flash("Wrong username or password.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- search ----------
@app.route("/")
@login_required
def index():
    return render_template("upload.html", genders=GENDERS)


def call_model(image, filename, **fields):
    resp = requests.post(app.config["MODEL_API_URL"],
                         headers={"X-API-Key": app.config["MODEL_API_KEY"]},
                         files={"image": (filename, io.BytesIO(image), "application/octet-stream")},
                         data={k: v for k, v in fields.items() if v}, timeout=30)
    resp.raise_for_status()
    return resp.json()


@app.route("/search", methods=["POST"])
@login_required
def search():
    file = request.files.get("photo")
    if not file or not file.filename:
        flash("Please choose a photo first.")
        return redirect(url_for("index"))
    if file.filename.rsplit(".", 1)[-1].lower() not in ALLOWED:
        flash("Only JPG and PNG images are accepted.")
        return redirect(url_for("index"))

    gender = request.form.get("gender") if request.form.get("gender") in GENDERS else None
    image = file.read()
    try:
        result = call_model(image, file.filename, gender=gender)
        if result["match_score"] < MATCH_THRESHOLD:
            # rule: nothing in the catalogue looks like this - don't pretend we have a match
            db().execute("INSERT INTO searches (user_id, predicted, confidence) VALUES (?, ?, ?)",
                         (session["user_id"], "Not recognised", result["confidence"]))
            db().commit()
            return render_template("not_found.html", supported=SUPPORTED,
                                   preview="data:image/jpeg;base64," + base64.b64encode(image).decode())
        confident = result["confidence"] >= CONFIDENCE_THRESHOLD
        if confident:
            # rule: when the model is confident, only recommend items of the same type
            result = call_model(image, file.filename, gender=gender, category=result["category"])
    except requests.RequestException:
        flash("The recommendation service is not available right now - please try again later.")
        return redirect(url_for("index"))

    # only the prediction is logged - the uploaded photo itself is never saved
    db().execute("INSERT INTO searches (user_id, predicted, confidence) VALUES (?, ?, ?)",
                 (session["user_id"], result["category"], result["confidence"]))
    db().commit()
    preview = "data:image/jpeg;base64," + base64.b64encode(image).decode()
    return render_template("results.html", r=result, confident=confident, gender=gender, preview=preview)


@app.route("/history")
@login_required
def history():
    rows = db().execute("SELECT * FROM searches WHERE user_id = ? ORDER BY id DESC LIMIT 20",
                        (session["user_id"],)).fetchall()
    return render_template("history.html", rows=rows)


@app.errorhandler(413)
def too_large(_):
    flash("That file is over 5 MB.")
    return redirect(url_for("index"))


init_db()

if __name__ == "__main__":
    app.run(port=5000, debug=False)
