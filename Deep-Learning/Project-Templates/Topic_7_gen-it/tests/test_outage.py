"""External dependency down: Supabase unreachable, or not configured at all.

The contract:
* sampling still answers with images and signed manifests, flagged
  ``logged: false`` and ``X-GS-Logged: false`` (the user is told, nothing is faked);
* audit endpoints are a clear 503 without leaking the database error;
* /evaluation falls back to the run record committed in the repo;
* /healthz stays 200 and reports ``degraded``.
"""
from __future__ import annotations

import uuid

import pytest

from shared import provenance


@pytest.mark.parametrize("path,body", [("/sample_vae", {"seed": 0, "n": 3}),
                                       ("/sample_ddpm", {"seed": 0, "n": 2, "steps": 10})])
def test_sampling_still_answers_when_supabase_is_down(outage, path, body):
    r = outage.post(path, json=body)
    assert r.status_code == 200
    out = r.json()
    assert out["logged"] is False and r.headers["X-GS-Logged"] == "false"
    assert len(out["samples"]) == body["n"]
    assert all(provenance.verify_signature(s["manifest"]) for s in out["samples"])


@pytest.mark.parametrize("path", ["/samples", f"/samples/{uuid.uuid4()}"])
def test_audit_is_503_without_leaking_internals(outage, path):
    r = outage.get(path)
    assert r.status_code == 503
    assert "temporarily unavailable" in r.json()["detail"]
    assert "secret-ref" not in r.text and "unreachable" not in r.text


def test_evaluation_falls_back_to_the_repo_record(outage):
    r = outage.get("/evaluation").json()
    assert r["runs_source"] == "repo" and {x["model"] for x in r["runs"]} >= {"vae", "ddpm"}


def test_healthz_is_degraded_but_up(outage):
    r = outage.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded" and body["supabase"]["ok"] is False
    assert body["models_loaded"] == {"vae": True, "ddpm": True}


def test_unconfigured_database_is_reported_not_crashed(monkeypatch):
    from api import db
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_KEY", raising=False)
    assert db.ping()["configured"] is False
    with pytest.raises(RuntimeError, match="not configured"):
        db.get_client()


def test_cold_start_loads_models_before_serving(monkeypatch):
    """A fresh process (Render waking up) loads and verifies both checkpoints in the lifespan hook,
    so the first request is served by ready models rather than racing a load."""
    from fastapi.testclient import TestClient

    from api import db, main

    for k in ("vae", "unet", "sched", "key"):
        main.STATE.pop(k, None)
    monkeypatch.setattr(db, "configured", lambda: False)
    monkeypatch.setattr(db, "ping", lambda: {"ok": False, "configured": False, "latency_ms": None, "error": None})
    with TestClient(main.app) as c:
        assert "unet" in main.STATE
        r = c.post("/sample_vae", json={"seed": 0, "n": 1})
        assert r.status_code == 200 and r.json()["logged"] is False
