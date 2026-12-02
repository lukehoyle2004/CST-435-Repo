"""GenStudio model service -- Cloud #2 (FastAPI on Render).

Serves the two pre-trained generative models and stands behind every image it
makes with a signed provenance manifest:

  POST /sample_vae        n images from the VAE prior            (+ manifests)
  POST /sample_ddpm       n images from the DDPM reverse process (+ manifests)
  POST /reconstruct       VAE encode -> decode of fresh inputs
  POST /forward_process   the DDPM forward (noising) process, for the Concepts tab
  GET  /evaluation        FID / IS results and the training runs
  GET  /samples           recent samples (hash + thumbnail)
  GET  /samples/{id}      a sample's manifest, verified (optionally re-generated)
  POST /provenance/verify verify a manifest someone hands you
  GET  /healthz, /version

Checkpoints are loaded once at startup from models/ and checked against the
sha256 recorded for the deployed runs in docs/experiments/runs.json. The service
refuses to start on weights it cannot identify, because every manifest names them.

Failure contract (tests/test_outage.py): if Supabase is down, sampling still
answers -- the images and their signed manifests are returned with
``logged: false`` and header ``X-GS-Logged: false`` -- while the audit endpoints,
which have nothing honest to show, return 503. /healthz stays 200 and says
``degraded``.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from api import db
from shared import provenance
from shared.data import CLASS_NAMES, generate_images, generate_one
from shared.schemas import (AuditResponse, DDPMSampleRequest, EvaluationResponse, GeneratedSample, Health,
                            ReconstructPair, ReconstructRequest, ReconstructResponse, SampleRequest,
                            SampleResponse, SampleRow, Verification, VerifyRequest, VerifyResponse, Version)
from src import checkpoints
from src.images import pixel_sha256, png_b64, thumb_b64, thumbnail, to_uint8
from src.models import ddpm_sample, to01, to_pm1, vae_reconstruct, vae_sample

ROOT = Path(__file__).resolve().parent.parent
RUNS_JSON = ROOT / "docs" / "experiments" / "runs.json"
EVAL_JSON = ROOT / "docs" / "experiments" / "evaluation.json"
DATA_NOISE = 0.05  # same as scripts/train.py TRAIN_DATA

torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))

STATE: dict = {"started": time.time()}
_load_lock = threading.Lock()


# ---------------------------------------------------------------------------
# model + key loading
# ---------------------------------------------------------------------------
def deployed_runs() -> dict:
    """{model: run row} for the deployed run of each model, from the repo record."""
    rows = json.loads(RUNS_JSON.read_text()) if RUNS_JSON.exists() else []
    return {r["model"]: r for r in rows if r.get("is_deployed")}


def load_models() -> None:
    """Load both checkpoints (verifying their hashes) and the signing key, once."""
    with _load_lock:
        if "vae" in STATE:
            return
        runs = deployed_runs()
        vae, vae_meta, vae_sha = checkpoints.load_vae(expected_sha256=runs.get("vae", {}).get("checkpoint_sha256"))
        unet, sched, ddpm_meta, ddpm_sha = checkpoints.load_ddpm(
            expected_sha256=runs.get("ddpm", {}).get("checkpoint_sha256"))
        key, persistent = provenance.load_signing_key()
        STATE.update(
            vae=vae, vae_info={"run_name": vae_meta["run_name"], "checkpoint_sha256": vae_sha},
            unet=unet, sched=sched, ddpm_info={"run_name": ddpm_meta["run_name"], "checkpoint_sha256": ddpm_sha},
            key=key, key_persistent=persistent, public_key=provenance.public_key_b64(key),
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load at startup, not on the first request: Render's health check then only
    # passes once the models are usable, and no user request pays the load.
    load_models()
    yield


app = FastAPI(title="GenStudio API", version="1.0.0", lifespan=lifespan,
              description="VAE vs DDPM sampling with signed C2PA-style provenance manifests.")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["X-GS-Logged"])


def _info(model: str) -> dict:
    return STATE[f"{model}_info"]


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def _generate(model: str, seed: int, n: int, steps: Optional[int], trajectory: bool = False):
    """Run the sampler. Returns (uint8 images [n,28,28], trajectory snapshots)."""
    if model == "vae":
        return to_uint8(vae_sample(STATE["vae"], n, seed)), {}
    snaps_at = tuple(int(round(f * (steps - 1))) for f in (0.0, 0.25, 0.5, 0.75, 0.9)) if trajectory else ()
    imgs, snaps = ddpm_sample(STATE["unet"], STATE["sched"], n, seed, steps=steps, return_trajectory=snaps_at)
    return to_uint8(imgs), snaps


def _sample(model: str, seed: int, n: int, steps: Optional[int], trajectory: bool, response: Response) -> SampleResponse:
    t0 = time.perf_counter()
    imgs, snaps = _generate(model, seed, n, steps, trajectory)
    latency = (time.perf_counter() - t0) * 1000
    info = _info(model)
    samples, rows, manifests = [], [], []
    for i, img in enumerate(imgs):
        sid = str(uuid.uuid4())
        psha, thumb = pixel_sha256(img), thumbnail(img)
        man = provenance.build_manifest(
            model=model, pixel_sha256=psha, thumb_sha256=pixel_sha256(thumb), width=img.shape[1], height=img.shape[0],
            run_name=info["run_name"], checkpoint_sha256=info["checkpoint_sha256"], seed=seed, batch_size=n,
            index=i, steps=steps, key=STATE["key"], sample_id=sid)
        samples.append(GeneratedSample(sample_id=sid, index=i, image_png=png_b64(img), pixel_sha256=psha, manifest=man))
        rows.append({"sample_id": sid, "model": model, "run_name": info["run_name"], "seed": seed, "batch_size": n,
                     "idx": i, "steps": steps, "pixel_sha256": psha, "thumb_b64": thumb_b64(img),
                     "source": os.environ.get("GS_SOURCE", "api")})
        manifests.append({"sample_id": sid, "manifest": man, "key_id": man["signature"]["key_id"],
                          "signature": man["signature"]["value"]})
    logged = False
    if db.configured():
        try:
            db.insert_samples(rows, manifests)
            logged = True
        except Exception:
            logged = False
    response.headers["X-GS-Logged"] = str(logged).lower()
    traj = None
    if trajectory:
        traj =[{"step": k, "t_fraction": round(1 - k / max(1, steps - 1), 3),
                 "grid_png": png_b64(np.concatenate(list(to_uint8(v[:8])), axis=1))}
                for k, v in sorted(snaps.items())]
    return SampleResponse(model=model, run_name=info["run_name"], checkpoint_sha256=info["checkpoint_sha256"],
                          seed=seed, n=n, steps=steps, latency_ms=round(latency, 1), logged=logged,
                          samples=samples, trajectory=traj)


@app.post("/sample_vae", response_model=SampleResponse, tags=["sample"])
def sample_vae(req: SampleRequest, response: Response) -> SampleResponse:
    """Draw z ~ N(0, I) and decode: one network pass per image."""
    return _sample("vae", req.seed, req.n, None, False, response)


@app.post("/sample_ddpm", response_model=SampleResponse, tags=["sample"])
def sample_ddpm(req: DDPMSampleRequest, response: Response) -> SampleResponse:
    """Start from pure noise and run `steps` reverse-diffusion steps. Deterministic in (seed, n, steps)."""
    return _sample("ddpm", req.seed, req.n, req.steps, req.trajectory, response)


# ---------------------------------------------------------------------------
# reconstruction + forward process (teaching endpoints)
# ---------------------------------------------------------------------------
@app.post("/reconstruct", response_model=ReconstructResponse, tags=["reconstruct"])
def reconstruct(req: ReconstructRequest) -> ReconstructResponse:
    """Encode fresh synthetic inputs to their posterior mean and decode them."""
    imgs, labels = [], []
    for i in range(req.n):
        img, lbl = generate_one(noise=DATA_NOISE, seed=req.seed * 1000 + i, kind=req.true_class)
        imgs.append(img)
        labels.append(lbl)
    x = torch.from_numpy(np.stack(imgs).astype(np.float32) / 255.0).unsqueeze(1)
    recon, _ = vae_reconstruct(STATE["vae"], x)
    r8 = to_uint8(recon)
    pairs = [ReconstructPair(input_png=png_b64(a), recon_png=png_b64(b), class_name=CLASS_NAMES[lbl],
                             recon_mse=float(((a / 255.0 - b / 255.0) ** 2).mean()))
             for a, b, lbl in zip(imgs, r8, labels)]
    return ReconstructResponse(run_name=_info("vae")["run_name"], pairs=pairs,
                               mean_recon_mse=float(np.mean([p.recon_mse for p in pairs])))


@app.post("/forward_process", tags=["concepts"])
def forward_process(seed: int = Query(0, ge=0), n: int = Query(4, ge=1, le=8)) -> dict:
    """x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps at several t: what the DDPM learns to undo."""
    sched = STATE["sched"]
    images, _ = generate_images(n, noise=DATA_NOISE, seed=seed)
    x0 = to_pm1(torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1))
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(x0.shape, generator=g)
    out = []
    for frac in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        t = min(sched.T - 1, int(round(frac * (sched.T - 1))))
        xt = sched.q_sample(x0, torch.full((n,), t), eps).clamp(-1, 1)
        out.append({"t": t, "alpha_bar": round(float(sched.alpha_bars[t]), 5),
                    "grid_png": png_b64(np.concatenate(list(to_uint8(to01(xt))), axis=1), scale=2)})
    return {"T": sched.T, "frames": out}


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
@app.get("/evaluation", response_model=EvaluationResponse, tags=["evaluation"])
def evaluation() -> EvaluationResponse:
    """FID / IS from scripts/evaluate.py, plus every training run (Supabase, else the repo record)."""
    ev = json.loads(EVAL_JSON.read_text()) if EVAL_JSON.exists() else None
    try:
        runs, source = db.list_runs(), "supabase"
        if not runs:
            raise LookupError
    except Exception:
        runs = json.loads(RUNS_JSON.read_text()) if RUNS_JSON.exists() else []
        source = "repo"
    return EvaluationResponse(evaluation=ev, runs=runs, runs_source=source)


# ---------------------------------------------------------------------------
# audit + provenance
# ---------------------------------------------------------------------------
def _db_or_503(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception:
        raise HTTPException(status_code=503, detail="The sample store is temporarily unavailable; "
                                                    "audit records cannot be read right now.")


def _verify(manifest: dict) -> Verification:
    errs = provenance.schema_errors(manifest)
    sig_ok = not errs and provenance.verify_signature(manifest)
    ours = sig_ok and provenance.verify_signature(manifest, STATE["public_key"])
    ckpt_ok = False
    if not errs:
        m = provenance.assertion(manifest, "genstudio.model")
        ckpt_ok = m.get("model") in ("vae", "ddpm") and m.get("checkpoint_sha256") == _info(m["model"])["checkpoint_sha256"]
    return Verification(schema_ok=not errs, schema_errors=errs, signature_valid=sig_ok,
                        signed_by_this_service=ours, checkpoint_matches_served=ckpt_ok)


@app.get("/samples", response_model=list[SampleRow], tags=["audit"])
def list_samples(limit: int = Query(50, ge=1, le=200), model: Optional[str] = Query(None, pattern="^(vae|ddpm)$")):
    rows = _db_or_503(db.recent_samples, limit, model)
    return [SampleRow(**{**r, "created_at": str(r.get("created_at"))}) for r in rows]


@app.get("/samples/{sample_id}", response_model=AuditResponse, tags=["audit"])
def audit_sample(sample_id: str, reproduce: bool = False) -> AuditResponse:
    """A sample's stored manifest, verified; with reproduce=true the sampler is re-run from the manifest."""
    try:
        uuid.UUID(sample_id)
    except ValueError:
        raise HTTPException(status_code=422, detail="sample_id must be a UUID")
    row = _db_or_503(db.get_sample, sample_id)
    manifest = _db_or_503(db.get_manifest, sample_id) if row else None
    if row is None or manifest is None:
        raise HTTPException(status_code=404, detail="sample_id not found")
    v = _verify(manifest)
    if reproduce and v.checkpoint_matches_served:
        s = provenance.assertion(manifest, "genstudio.sampling")
        model = provenance.assertion(manifest, "genstudio.model")["model"]
        if s["batch_size"] > (32 if model == "ddpm" else 64):
            raise HTTPException(status_code=422, detail="batch too large to reproduce")
        imgs, _ = _generate(model, s["seed"], s["batch_size"], s["steps"])
        img = imgs[s["index"]]
        v.reproduced = pixel_sha256(img) == manifest["asset"]["pixel_sha256"]
        v.reproduced_png = png_b64(img, scale=4)
    return AuditResponse(sample=SampleRow(**{**row, "created_at": str(row.get("created_at"))}),
                         manifest=manifest, verification=v)


@app.post("/provenance/verify", response_model=VerifyResponse, tags=["audit"])
def verify_manifest(req: VerifyRequest) -> VerifyResponse:
    """Check a manifest offline: schema, signature, signer, checkpoint, and (optionally) the pixel binding."""
    v = _verify(req.manifest)
    binding = None
    if req.pixel_sha256 is not None and v.schema_ok:
        binding = req.pixel_sha256.lower() == req.manifest["asset"]["pixel_sha256"]
    return VerifyResponse(verification=v, binding=binding)


@app.get("/provenance/public_key", tags=["audit"])
def public_key() -> dict:
    return {"alg": "Ed25519", "public_key": STATE["public_key"], "key_id": provenance.key_id(STATE["public_key"]),
            "persistent": STATE["key_persistent"]}


# ---------------------------------------------------------------------------
# ops
# ---------------------------------------------------------------------------
@app.get("/healthz", response_model=Health, tags=["ops"])
def healthz() -> Health:
    sb = db.ping()
    loaded = {"vae": "vae" in STATE, "ddpm": "unet" in STATE}
    ok = all(loaded.values()) and sb["ok"] and STATE.get("key_persistent", False)
    return Health(status="ok" if ok else "degraded", models_loaded=loaded, supabase=sb,
                  signing_key_persistent=STATE.get("key_persistent", False),
                  uptime_s=round(time.time() - STATE["started"], 1))


def _git_sha() -> str:
    if os.environ.get("RENDER_GIT_COMMIT"):
        return os.environ["RENDER_GIT_COMMIT"][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


@app.get("/version", response_model=Version, tags=["ops"])
def version() -> Version:
    url = os.environ.get("SUPABASE_URL", "")
    ref = url.split("//", 1)[1].split(".", 1)[0] if url.startswith("https://") else None
    return Version(git_sha=_git_sha(), torch_version=torch.__version__, supabase_project_ref=ref,
                   checkpoints={"vae": _info("vae"), "ddpm": _info("ddpm")},
                   public_key=STATE["public_key"], key_id=provenance.key_id(STATE["public_key"]))
