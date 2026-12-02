"""Live Supabase round trip: sample -> gs_samples + provenance_manifests -> read back -> verify.

Skipped unless SUPABASE_URL and SUPABASE_SERVICE_KEY are set (in .env or the
environment), so CI without secrets stays green. Rows are written with
source='test' (hidden from the audit tab) and deleted afterwards.

    pytest tests/test_supabase_roundtrip.py -v
"""
from __future__ import annotations

import os

import pytest

from shared import provenance

pytestmark = pytest.mark.skipif(
    not (os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY")),
    reason="no live Supabase credentials")


def test_sample_manifest_roundtrip_through_supabase():
    from fastapi.testclient import TestClient

    from api import db, main

    with TestClient(main.app) as c:
        out = c.post("/sample_vae", json={"seed": 424242, "n": 2}).json()
        ids = [s["sample_id"] for s in out["samples"]]
        try:
            assert out["logged"] is True
            for s in out["samples"]:
                row = db.get_sample(s["sample_id"])
                assert row["pixel_sha256"] == s["pixel_sha256"] and len(row["thumb_b64"]) == 68
                stored = db.get_manifest(s["sample_id"])
                # jsonb reorders keys; the signature is over the canonical (sorted) form
                assert stored == s["manifest"]
                assert provenance.verify_signature(stored, main.STATE["public_key"])
            audit = c.get(f"/samples/{ids[0]}", params={"reproduce": True}).json()
            assert audit["verification"]["reproduced"] is True
            assert db.find_by_pixel_hash(out["samples"][0]["pixel_sha256"])
        finally:
            db.delete_samples(ids)
        assert db.get_sample(ids[0]) is None and db.get_manifest(ids[0]) is None  # cascade
