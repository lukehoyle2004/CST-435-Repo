"""Sample Audit: retrieve any past sample by sample_id, verify it, and re-generate it."""
from __future__ import annotations

import uuid

import pytest


@pytest.mark.parametrize("path,body", [("/sample_vae", {"seed": 21, "n": 6}),
                                       ("/sample_ddpm", {"seed": 21, "n": 3, "steps": 15})])
def test_audit_retrieves_verifies_and_reproduces(client, path, body):
    s = client.post(path, json=body).json()["samples"][-1]
    a = client.get(f"/samples/{s['sample_id']}", params={"reproduce": True}).json()
    assert a["sample"]["sample_id"] == s["sample_id"]
    assert a["manifest"] == s["manifest"]
    v = a["verification"]
    assert v["schema_ok"] and v["signature_valid"] and v["signed_by_this_service"] and v["checkpoint_matches_served"]
    assert v["reproduced"] is True and v["reproduced_png"]


def test_audit_without_reproduce_skips_regeneration(client):
    s = client.post("/sample_vae", json={"seed": 1, "n": 1}).json()["samples"][0]
    v = client.get(f"/samples/{s['sample_id']}").json()["verification"]
    assert v["reproduced"] is None


def test_tampered_stored_manifest_is_caught(client):
    s = client.post("/sample_vae", json={"seed": 2, "n": 1}).json()["samples"][0]
    client.store.manifests[s["sample_id"]]["manifest"]["assertions"][2]["data"]["seed"] = 3
    v = client.get(f"/samples/{s['sample_id']}", params={"reproduce": True}).json()["verification"]
    assert v["signature_valid"] is False


def test_list_samples_newest_first_and_filtered(client):
    client.post("/sample_vae", json={"seed": 1, "n": 2})
    client.post("/sample_ddpm", json={"seed": 1, "n": 1, "steps": 10})
    rows = client.get("/samples").json()
    assert [r["model"] for r in rows] == ["ddpm", "vae", "vae"]
    assert all(r["model"] == "vae" for r in client.get("/samples", params={"model": "vae"}).json())


def test_unknown_and_malformed_ids(client):
    assert client.get(f"/samples/{uuid.uuid4()}").status_code == 404
    assert client.get("/samples/not-a-uuid").status_code == 422
