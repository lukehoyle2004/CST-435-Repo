"""Shared fixtures.

The API is tested against the REAL committed checkpoints (models/*.pt) -- they
are small, so there is no stand-in model. What is replaced is the database:

* ``client`` swaps api.db for ``FakeDB``, an in-memory store with the same
  function signatures that also enforces the CHECK constraints of
  db/migrations/001_init.sql, so a row the real database would reject fails here.
* ``outage`` makes every database call raise, to test graceful degradation.

The signing key is fixed for the session, so manifests made in one test verify
in another (as they would across requests on one Render instance).
"""
from __future__ import annotations

import base64
import os
import re
import uuid
from pathlib import Path

import pytest
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

TEST_KEY_B64 = base64.b64encode(bytes(range(32))).decode()  # deterministic test-only key
os.environ.setdefault("GENSTUDIO_SIGNING_KEY", TEST_KEY_B64)
os.environ["GS_SOURCE"] = "test"
os.environ.setdefault("TORCH_NUM_THREADS", "2")

HEX64 = re.compile(r"^[0-9a-f]{64}$")
DB_FUNCS = ("configured", "ping", "insert_samples", "recent_samples", "get_sample", "get_manifest", "list_runs")


class FakeDB:
    """In-memory gs_samples / provenance_manifests / gs_runs with the migration's constraints."""

    def __init__(self):
        self.samples: dict[str, dict] = {}
        self.manifests: dict[str, dict] = {}

    def configured(self):
        return True

    def ping(self):
        return {"ok": True, "configured": True, "latency_ms": 1.0, "error": None}

    def insert_samples(self, samples, manifests):
        allowed = {"sample_id", "model", "run_name", "seed", "batch_size", "idx", "steps",
                   "pixel_sha256", "thumb_b64", "source"}
        for s in samples:
            assert set(s) <= allowed, f"unexpected column(s) {set(s) - allowed}"  # no pixel column exists
            uuid.UUID(s["sample_id"])
            assert s["sample_id"] not in self.samples
            assert s["model"] in ("vae", "ddpm")
            assert 1 <= s["batch_size"] <= 64 and 0 <= s["idx"] < s["batch_size"]
            assert s["steps"] is None or 1 <= s["steps"] <= 1000
            assert HEX64.match(s["pixel_sha256"])
            assert len(s["thumb_b64"]) == 68
            assert s["source"] in ("api", "test")
        for m in manifests:
            assert m["sample_id"] in {s["sample_id"] for s in samples} | set(self.samples)  # FK
            assert m["manifest"]["sample_id"] == m["sample_id"]  # CHECK
            assert re.fullmatch(r"[0-9a-f]{16}", m["key_id"])
        for s in samples:
            self.samples[s["sample_id"]] = {**s, "created_at": "2026-12-01T00:00:00+00:00"}
        for m in manifests:
            self.manifests[m["sample_id"]] = m

    def recent_samples(self, limit=50, model=None):
        rows = [s for s in self.samples.values() if model in (None, s["model"])]
        return rows[::-1][:limit]

    def get_sample(self, sample_id):
        return self.samples.get(sample_id)

    def get_manifest(self, sample_id):
        m = self.manifests.get(sample_id)
        return m["manifest"] if m else None

    def list_runs(self):
        return []


def _client(monkeypatch, patch):
    from fastapi.testclient import TestClient

    from api import main

    patch()
    return TestClient(main.app)


@pytest.fixture
def client(monkeypatch):
    from api import db

    fake = FakeDB()

    def patch():
        for name in DB_FUNCS:
            monkeypatch.setattr(db, name, getattr(fake, name))

    with _client(monkeypatch, patch) as c:
        c.store = fake
        yield c


@pytest.fixture
def outage(monkeypatch):
    """Supabase configured but unreachable: every call raises."""
    from api import db

    def down(*_a, **_k):
        raise ConnectionError("supabase unreachable at https://secret-ref.supabase.co")

    def patch():
        monkeypatch.setattr(db, "configured", lambda: True)
        for name in ("insert_samples", "recent_samples", "get_sample", "get_manifest", "list_runs"):
            monkeypatch.setattr(db, name, down)
        monkeypatch.setattr(db, "ping", lambda: {"ok": False, "configured": True, "latency_ms": None,
                                                "error": "ConnectionError"})

    with _client(monkeypatch, patch) as c:
        yield c


def decode_png(b64: str):
    import io

    import numpy as np
    from PIL import Image

    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))))
