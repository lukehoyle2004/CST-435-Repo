"""Pydantic request/response models: the contract between the three clouds.

The UI imports nothing from here at runtime (it reads plain JSON), but the field
names below are exactly what it reads, and the API validates against them.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

MAX_BATCH = 64


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
class SampleRequest(BaseModel):
    seed: int = Field(0, ge=0, le=2**31 - 1, description="Seeds every random draw; same seed, same images.")
    n: int = Field(16, ge=1, le=MAX_BATCH, description="Images per request.")


class DDPMSampleRequest(SampleRequest):
    steps: int = Field(50, ge=10, le=400, description="Reverse steps (strided from the 400 trained).")
    n: int = Field(16, ge=1, le=32)
    trajectory: bool = Field(False, description="Also return snapshots of x_t along the reverse chain.")


class GeneratedSample(BaseModel):
    sample_id: str
    index: int
    image_png: str = Field(..., description="base64 PNG (display only; never stored).")
    pixel_sha256: str
    manifest: Dict[str, Any]


class SampleResponse(BaseModel):
    model: Literal["vae", "ddpm"]
    run_name: str
    checkpoint_sha256: str
    seed: int
    n: int
    steps: Optional[int] = None
    latency_ms: float
    logged: bool = Field(..., description="False if the samples could not be persisted (they still exist here).")
    samples: List[GeneratedSample]
    trajectory: Optional[List[Dict[str, Any]]] = Field(
        None, description="[{step, t_fraction, grid_png}] snapshots of the reverse process.")


# ---------------------------------------------------------------------------
# Reconstruction (VAE only: a DDPM has no encoder to a compact latent)
# ---------------------------------------------------------------------------
class ReconstructRequest(BaseModel):
    seed: int = Field(0, ge=0, le=2**31 - 1, description="Seed for the held-out-style inputs.")
    n: int = Field(8, ge=1, le=32)
    true_class: Optional[int] = Field(None, ge=0, le=3, description="Force one shape class.")


class ReconstructPair(BaseModel):
    input_png: str
    recon_png: str
    class_name: str
    recon_mse: float


class ReconstructResponse(BaseModel):
    run_name: str
    pairs: List[ReconstructPair]
    mean_recon_mse: float


# ---------------------------------------------------------------------------
# Evaluation / runs
# ---------------------------------------------------------------------------
class EvaluationResponse(BaseModel):
    evaluation: Optional[Dict[str, Any]] = Field(None, description="docs/experiments/evaluation.json")
    runs: List[Dict[str, Any]]
    runs_source: Literal["supabase", "repo"]


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------
class SampleRow(BaseModel):
    sample_id: str
    model: str
    run_name: str
    seed: int
    batch_size: int
    idx: int
    steps: Optional[int] = None
    pixel_sha256: str
    thumb_b64: str
    created_at: Optional[str] = None


class Verification(BaseModel):
    schema_ok: bool
    schema_errors: List[str]
    signature_valid: bool = Field(..., description="Signature verifies over the canonical claim.")
    signed_by_this_service: bool = Field(..., description="...and the key is this service's published key.")
    checkpoint_matches_served: bool = Field(..., description="The named checkpoint is the one this service runs.")
    reproduced: Optional[bool] = Field(None, description="Re-running the sampler gives the same pixel hash.")
    reproduced_png: Optional[str] = None


class AuditResponse(BaseModel):
    sample: SampleRow
    manifest: Dict[str, Any]
    verification: Verification


class VerifyRequest(BaseModel):
    manifest: Dict[str, Any]
    pixel_sha256: Optional[str] = Field(None, description="Hash of an image you hold, to check the binding.")


class VerifyResponse(BaseModel):
    verification: Verification
    binding: Optional[bool] = Field(None, description="pixel_sha256 given and equal to the manifest's asset hash.")


# ---------------------------------------------------------------------------
# Ops
# ---------------------------------------------------------------------------
class Health(BaseModel):
    status: Literal["ok", "degraded"]
    models_loaded: Dict[str, bool]
    supabase: Dict[str, Any]
    signing_key_persistent: bool
    uptime_s: float


class Version(BaseModel):
    git_sha: str
    torch_version: str
    supabase_project_ref: Optional[str]
    checkpoints: Dict[str, Dict[str, Any]]
    public_key: str
    key_id: str
