"""Sample shape and content: what /sample_vae and /sample_ddpm return, and what they store."""
from __future__ import annotations

import numpy as np
import pytest

from src.images import pixel_sha256
from tests.conftest import HEX64, decode_png


@pytest.mark.parametrize("path,body", [("/sample_vae", {"seed": 3, "n": 12}),
                                       ("/sample_ddpm", {"seed": 3, "n": 4, "steps": 10})])
def test_sample_shape_and_count(client, path, body):
    r = client.post(path, json=body)
    assert r.status_code == 200
    out = r.json()
    assert out["n"] == body["n"] and len(out["samples"]) == body["n"]
    assert [s["index"] for s in out["samples"]] == list(range(body["n"]))
    for s in out["samples"]:
        arr = decode_png(s["image_png"])
        assert arr.shape == (28, 28) and arr.dtype == np.uint8
        # the hash in the response and in the manifest is the hash of exactly these pixels
        assert s["pixel_sha256"] == pixel_sha256(arr) == s["manifest"]["asset"]["pixel_sha256"]
        assert s["manifest"]["sample_id"] == s["sample_id"]
    assert len({s["sample_id"] for s in out["samples"]}) == body["n"]


def test_samples_are_persisted_as_hash_and_thumbnail_only(client):
    out = client.post("/sample_vae", json={"seed": 1, "n": 5}).json()
    assert out["logged"] is True
    stored = client.store.samples
    assert len(stored) == 5
    for s in out["samples"]:
        row = stored[s["sample_id"]]
        assert row["pixel_sha256"] == s["pixel_sha256"] and HEX64.match(row["pixel_sha256"])
        assert len(row["thumb_b64"]) == 68  # 49 bytes: a 7x7 thumbnail and nothing more
        assert "image_png" not in row
        assert client.store.manifests[s["sample_id"]]["manifest"] == s["manifest"]


def test_samples_look_like_the_data(client):
    """Trained models, not noise: images are mostly dark background with bright strokes."""
    for path, body in (("/sample_vae", {"seed": 0, "n": 16}), ("/sample_ddpm", {"seed": 0, "n": 8, "steps": 50})):
        imgs = np.stack([decode_png(s["image_png"]) for s in client.post(path, json=body).json()["samples"]]) / 255.0
        assert 0.03 < imgs.mean() < 0.45, path          # the data's mean intensity is ~0.15
        assert (imgs < 0.2).mean() > 0.5, path          # most pixels are background
        assert (imgs > 0.7).mean() > 0.02, path         # and there is a bright shape


@pytest.mark.parametrize("path,body", [("/sample_vae", {"n": 65}), ("/sample_ddpm", {"n": 33}),
                                       ("/sample_ddpm", {"steps": 5}), ("/sample_vae", {"seed": -1})])
def test_out_of_range_requests_are_rejected(client, path, body):
    assert client.post(path, json=body).status_code == 422


def test_reconstruct_shape_and_error(client):
    out = client.post("/reconstruct", json={"seed": 2, "n": 6}).json()
    assert len(out["pairs"]) == 6
    for p in out["pairs"]:
        assert decode_png(p["input_png"]).shape == decode_png(p["recon_png"]).shape == (28, 28)
        assert p["class_name"] in ("horizontal", "vertical", "diagonal", "block")
    assert out["mean_recon_mse"] < 0.05  # a trained VAE; an untrained one is ~0.2


def test_ddpm_trajectory_snapshots(client):
    out = client.post("/sample_ddpm", json={"seed": 0, "n": 2, "steps": 20, "trajectory": True}).json()
    steps = [t["step"] for t in out["trajectory"]]
    assert steps == sorted(steps) and steps[0] == 0
    assert decode_png(out["trajectory"][0]["grid_png"]).shape == (28, 56)
