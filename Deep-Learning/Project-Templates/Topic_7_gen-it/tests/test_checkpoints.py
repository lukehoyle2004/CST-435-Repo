"""The served weights are the recorded weights, and unknown weights are refused."""
from __future__ import annotations

import json
import shutil

import pytest

from src import checkpoints

RUNS = json.loads((checkpoints.ROOT / "docs" / "experiments" / "runs.json").read_text())


@pytest.mark.parametrize("model,path", [("vae", checkpoints.VAE_PATH), ("ddpm", checkpoints.DDPM_PATH)])
def test_committed_checkpoint_matches_its_recorded_run(model, path):
    deployed = [r for r in RUNS if r["model"] == model and r["is_deployed"]]
    assert len(deployed) == 1
    assert checkpoints.sha256_bytes(path.read_bytes()) == deployed[0]["checkpoint_sha256"]


def test_tampered_checkpoint_is_refused(tmp_path):
    bad = tmp_path / "vae.pt"
    shutil.copy(checkpoints.VAE_PATH, bad)
    with bad.open("ab") as f:
        f.write(b"\x00")
    good = checkpoints.sha256_bytes(checkpoints.VAE_PATH.read_bytes())
    with pytest.raises(ValueError, match="refusing to serve"):
        checkpoints.load_vae(bad, expected_sha256=good)


def test_version_reports_the_served_hashes(client):
    v = client.get("/version").json()
    for model in ("vae", "ddpm"):
        assert v["checkpoints"][model]["checkpoint_sha256"] == next(
            r["checkpoint_sha256"] for r in RUNS if r["model"] == model and r["is_deployed"])
