"""DDPM (and VAE) sampling is a pure function of (checkpoint, seed, n, steps).

This is what lets a manifest's sampling assertion be checked by re-running the
sampler (tests/test_audit.py) -- and what makes a fixed-seed request a fair
basis for comparing the two models.
"""
from __future__ import annotations

import torch

from src import checkpoints
from src.models import ddpm_sample


def hashes(resp):
    return [s["pixel_sha256"] for s in resp.json()["samples"]]


def test_sample_ddpm_is_deterministic_under_a_fixed_seed(client):
    body = {"seed": 1234, "n": 4, "steps": 25}
    a, b = client.post("/sample_ddpm", json=body), client.post("/sample_ddpm", json=body)
    assert hashes(a) == hashes(b)
    # ...but each request is its own provenance event
    assert {s["sample_id"] for s in a.json()["samples"]}.isdisjoint(s["sample_id"] for s in b.json()["samples"])


def test_seed_and_steps_change_the_images(client):
    base = hashes(client.post("/sample_ddpm", json={"seed": 1, "n": 2, "steps": 25}))
    assert hashes(client.post("/sample_ddpm", json={"seed": 2, "n": 2, "steps": 25})) != base
    assert hashes(client.post("/sample_ddpm", json={"seed": 1, "n": 2, "steps": 50})) != base


def test_sample_vae_is_deterministic_under_a_fixed_seed(client):
    body = {"seed": 77, "n": 8}
    assert hashes(client.post("/sample_vae", json=body)) == hashes(client.post("/sample_vae", json=body))


def test_ddpm_sampler_is_bit_identical_at_tensor_level():
    unet, sched, _, _ = checkpoints.load_ddpm()
    a, _ = ddpm_sample(unet, sched, 3, seed=9, steps=15)
    b, _ = ddpm_sample(unet, sched, 3, seed=9, steps=15)
    assert torch.equal(a, b)


def test_ddpm_sampling_does_not_touch_the_global_rng():
    """The sampler draws only from its own generator, so other code cannot perturb it (or be perturbed)."""
    unet, sched, _, _ = checkpoints.load_ddpm()
    torch.manual_seed(0)
    before = torch.rand(1)
    torch.manual_seed(0)
    ddpm_sample(unet, sched, 1, seed=5, steps=10)
    assert torch.equal(torch.rand(1), before)
