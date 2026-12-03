"""SkinSure API load test.

Usage::

    locust -f tests/load/locustfile.py --host http://localhost:8000

Requires the ``locust`` package (install with ``pip install -e .[load]``).
"""
from __future__ import annotations

import io
import json
import random
import uuid

from locust import HttpUser, between, task
from PIL import Image


def _make_tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (1, 1), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


_TINY_PNG = _make_tiny_png()

_SAMPLE_METADATA = json.dumps({
    "patient_name": "Load Test Patient",
    "age": 30,
    "sex": "male",
    "fitzpatrick_type": 5,
    "patient_location": "Mumbai",
    "medical_history": "None",
})


class SkinSureUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        self.client.headers.update({"X-Request-ID": uuid.uuid4().hex})

    @task(3)
    def health_check(self):
        self.client.get("/health")

    @task(2)
    def submit_feedback(self):
        self.client.post("/feedback", json={
            "request_id": uuid.uuid4().hex,
            "rating": random.choice(["up", "down"]),
            "comment": "load test feedback",
        })

    @task(1)
    def predict_image(self):
        self.client.headers["X-Request-ID"] = uuid.uuid4().hex
        self.client.post(
            "/predict",
            data={"metadata": _SAMPLE_METADATA},
            files={"image": ("test.png", _TINY_PNG, "image/png")},
        )
