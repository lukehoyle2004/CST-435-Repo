"""The provenance manifest: schema, signature, tamper-evidence, and the pixel binding."""
from __future__ import annotations

import copy
import json

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from shared import provenance
from tests.conftest import HEX64


def one_manifest(client, path="/sample_vae", body=None):
    return client.post(path, json=body or {"seed": 5, "n": 1}).json()["samples"][0]["manifest"]


def test_manifest_schema(client):
    m = one_manifest(client, "/sample_ddpm", {"seed": 5, "n": 1, "steps": 10})
    assert provenance.schema_errors(m) == []
    assert m["manifest_version"] == provenance.MANIFEST_VERSION
    assert HEX64.match(m["asset"]["pixel_sha256"]) and HEX64.match(m["asset"]["thumbnail_sha256"])
    action = provenance.assertion(m, "c2pa.actions")["actions"][0]
    assert action["action"] == "c2pa.created"
    assert action["digitalSourceType"].endswith("/trainedAlgorithmicMedia")
    model = provenance.assertion(m, "genstudio.model")
    assert model["model"] == "ddpm" and HEX64.match(model["checkpoint_sha256"])
    assert provenance.assertion(m, "genstudio.sampling") == {"seed": 5, "batch_size": 1, "index": 0, "steps": 10}
    assert m["signature"]["alg"] == "Ed25519" and len(m["signature"]["key_id"]) == 16


def test_signature_verifies_and_names_this_service(client):
    m = one_manifest(client)
    pub = client.get("/provenance/public_key").json()["public_key"]
    assert provenance.verify_signature(m, trusted_public_key_b64=pub)


def test_any_edit_breaks_the_signature(client):
    m = one_manifest(client)
    for path, value in ((("asset", "pixel_sha256"), "0" * 64), (("claim_generator",), "someone else"),
                        (("assertions", 2, "data", "seed"), 6), (("created_at",), "2020-01-01T00:00:00+00:00")):
        bad = copy.deepcopy(m)
        target = bad
        for k in path[:-1]:
            target = target[k]
        target[path[-1]] = value
        assert not provenance.verify_signature(bad), path


def test_key_order_does_not_matter(client):
    """Postgres jsonb reorders object keys; the canonical form sorts them, so a stored manifest still verifies."""
    m = one_manifest(client)
    shuffled = json.loads(json.dumps(m, sort_keys=True)[::-1][::-1])
    shuffled = dict(reversed(list(shuffled.items())))
    assert provenance.verify_signature(shuffled)


def test_a_forged_manifest_signed_with_another_key_is_not_ours(client):
    m = one_manifest(client)
    forged = provenance.build_manifest(
        model="vae", pixel_sha256=m["asset"]["pixel_sha256"], thumb_sha256=m["asset"]["thumbnail_sha256"],
        width=28, height=28, run_name="vae-forged", checkpoint_sha256="f" * 64, seed=0, batch_size=1, index=0,
        steps=None, key=Ed25519PrivateKey.generate())
    r = client.post("/provenance/verify", json={"manifest": forged}).json()["verification"]
    assert r["signature_valid"] is True              # internally consistent...
    assert r["signed_by_this_service"] is False      # ...but not by this service
    assert r["checkpoint_matches_served"] is False


def test_verify_endpoint_checks_the_pixel_binding(client):
    s = client.post("/sample_vae", json={"seed": 8, "n": 1}).json()["samples"][0]
    ok = client.post("/provenance/verify", json={"manifest": s["manifest"], "pixel_sha256": s["pixel_sha256"]}).json()
    assert ok["binding"] is True and ok["verification"]["signed_by_this_service"] is True
    bad = client.post("/provenance/verify", json={"manifest": s["manifest"], "pixel_sha256": "a" * 64}).json()
    assert bad["binding"] is False


def test_malformed_manifest_reports_errors_not_500(client):
    r = client.post("/provenance/verify", json={"manifest": {"sample_id": "x"}})
    assert r.status_code == 200
    v = r.json()["verification"]
    assert v["schema_ok"] is False and v["signature_valid"] is False and v["schema_errors"]
