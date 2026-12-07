"""Measure how fast the model API responds.

Start the API first (python api.py), then run:  python benchmark.py
Sends 200 catalogue images one at a time and reports response times.
"""
import os
import statistics
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
URL = os.environ.get("MODEL_API_URL", "http://127.0.0.1:5001/api/predict")
KEY = os.environ.get("MODEL_API_KEY", "dev-key-change-me")
CATALOGUE = os.path.join(HERE, "..", "web_app", "static", "catalogue")
N = 200

files = sorted(os.listdir(CATALOGUE))[:N]
session = requests.Session()

# warm-up so the first-request overhead isn't counted
with open(os.path.join(CATALOGUE, files[0]), "rb") as f:
    session.post(URL, headers={"X-API-Key": KEY}, files={"image": f})

times = []
for name in files:
    with open(os.path.join(CATALOGUE, name), "rb") as f:
        start = time.perf_counter()
        r = session.post(URL, headers={"X-API-Key": KEY}, files={"image": f})
        times.append((time.perf_counter() - start) * 1000)
    r.raise_for_status()

times.sort()
print(f"{len(times)} requests")
print(f"median {statistics.median(times):.1f} ms | mean {statistics.mean(times):.1f} ms | "
      f"95th percentile {times[int(0.95 * len(times))]:.1f} ms | max {times[-1]:.1f} ms")
print(f"throughput (one at a time): {1000 / statistics.mean(times):.0f} requests/second")
