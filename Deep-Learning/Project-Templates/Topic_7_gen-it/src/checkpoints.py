"""Save and load the two checkpoints, identified by the sha256 of their bytes.

The served checkpoints live in ``models/`` and are small enough to commit
(VAE ~3 MB, DDPM ~1.5 MB), so the Render build needs no download step. The hash
of each file is recorded in docs/experiments/runs.json when it is trained, is
checked again when it is loaded, and is written into every provenance manifest:
a manifest therefore names the exact weights that produced its sample.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import asdict
from pathlib import Path
from typing import Tuple

import torch

from src.models import UNet, VAE, DDPMConfig, NoiseSchedule, VAEConfig

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
VAE_PATH = MODELS_DIR / "vae.pt"
DDPM_PATH = MODELS_DIR / "ddpm.pt"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(model: torch.nn.Module, path: Path, meta: dict) -> str:
    """Write {config, state_dict, meta} and return the file's sha256."""
    buf = io.BytesIO()
    torch.save({"config": asdict(model.cfg), "state_dict": model.state_dict(), "meta": meta}, buf)
    data = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256_bytes(data)


def _read(path: Path, expected_sha256: str | None) -> Tuple[dict, str]:
    data = path.read_bytes()
    digest = sha256_bytes(data)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"{path.name}: sha256 {digest[:12]}... does not match the "
                         f"recorded {expected_sha256[:12]}...; refusing to serve unknown weights")
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return obj, digest


def load_vae(path: Path = VAE_PATH, expected_sha256: str | None = None) -> Tuple[VAE, dict, str]:
    obj, digest = _read(path, expected_sha256)
    cfg = dict(obj["config"])
    cfg["hidden"] = tuple(cfg["hidden"])
    model = VAE(VAEConfig(**cfg))
    model.load_state_dict(obj["state_dict"])
    return model.eval(), obj["meta"], digest


def load_ddpm(path: Path = DDPM_PATH, expected_sha256: str | None = None) -> Tuple[UNet, NoiseSchedule, dict, str]:
    obj, digest = _read(path, expected_sha256)
    cfg = DDPMConfig(**obj["config"])
    model = UNet(cfg)
    model.load_state_dict(obj["state_dict"])
    return model.eval(), NoiseSchedule(cfg), obj["meta"], digest
