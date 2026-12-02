"""Train the VAE and the DDPM offline, seeded, and record every run.

    python -m scripts.train                 # both models, the deployed settings
    python -m scripts.train --model vae --epochs 5 --seed 1 --no-deploy

Training happens here, not behind an HTTP endpoint: a DDPM takes minutes of CPU
and Render's free instance has 0.1 of one. Each run appends a row to
docs/experiments/runs.json (hyperparameters, seed, loss curve, held-out metrics,
checkpoint sha256, wall time); scripts/publish_runs.py copies those rows to
Supabase. A run with --deploy (the default) also overwrites models/<model>.pt,
which is what the API serves.

Reproducibility: the data is regenerated from its seed, every random draw
(init, shuffling, timesteps, noise) comes from a seeded torch.Generator, and the
thread count is fixed, so the same command reproduces the same checkpoint hash
on the same machine and torch build.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from shared.data import generate_images
from src import checkpoints
from src.models import (DDPMConfig, NoiseSchedule, UNet, VAE, VAEConfig, ddpm_loss,
                        ddpm_sample, n_params, to_pm1, vae_loss, vae_reconstruct, vae_sample)
from src.images import save_grid

ROOT = Path(__file__).resolve().parent.parent
RUNS_JSON = ROOT / "docs" / "experiments" / "runs.json"
GALLERY_DIR = ROOT / "docs" / "experiments" / "galleries"

# The dataset every model is trained and evaluated on (parameters only; the
# pixels are regenerated from the seeds). Held-out images use a different seed,
# so no held-out image is a training image.
TRAIN_DATA = {"n_rows": 8000, "noise": 0.05, "seed": 42}
HELDOUT_DATA = {"n_rows": 2000, "noise": 0.05, "seed": 4242}
THREADS = 8


def load_split(spec: dict) -> torch.Tensor:
    images, _ = generate_images(spec["n_rows"], noise=spec["noise"], seed=spec["seed"])
    return torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1)  # [N,1,28,28] in [0,1]


def _batches(n: int, batch_size: int, g: torch.Generator):
    perm = torch.randperm(n, generator=g)
    for s in range(0, n, batch_size):
        yield perm[s:s + batch_size]


def train_vae(seed: int, epochs: int, lr: float, batch_size: int, latent_dim: int = 4) -> tuple[VAE, dict]:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    x_train, x_test = load_split(TRAIN_DATA), load_split(HELDOUT_DATA)
    model = VAE(VAEConfig(latent_dim=latent_dim))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in _batches(len(x_train), batch_size, g):
            xb = x_train[idx]
            logits, mu, logvar = model(xb, generator=g)
            recon, kl = vae_loss(logits, xb, mu, logvar)
            loss = recon + kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / len(x_train))
    model.eval()
    with torch.no_grad():
        mu, logvar = model.encode(x_test)
        recon, kl = vae_loss(model.decode_logits(mu), x_test, mu, logvar)
        recon_mse = float(((model.decode(mu) - x_test) ** 2).mean())
    metrics = {"heldout_recon_bce": float(recon), "heldout_kl": float(kl),
               "heldout_elbo": -float(recon + kl), "heldout_recon_mse": recon_mse}
    return model, {"loss_history": history, "metrics": metrics}


def train_ddpm(seed: int, epochs: int, lr: float, batch_size: int) -> tuple[UNet, dict]:
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    cfg = DDPMConfig()
    sched = NoiseSchedule(cfg)
    x_train, x_test = to_pm1(load_split(TRAIN_DATA)), to_pm1(load_split(HELDOUT_DATA))
    model = UNet(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    total_steps = epochs * ((len(x_train) + batch_size - 1) // batch_size)
    lr_sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in _batches(len(x_train), batch_size, g):
            loss = ddpm_loss(model, sched, x_train[idx], generator=g)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lr_sched.step()
            total += loss.item() * len(idx)
        history.append(total / len(x_train))
        print(f"  ddpm epoch {epoch + 1}/{epochs}  L_simple={history[-1]:.4f}", flush=True)
    model.eval()
    # Held-out L_simple with a fixed generator, so the number is comparable across runs.
    eg = torch.Generator().manual_seed(0)
    with torch.no_grad():
        losses = [ddpm_loss(model, sched, x_test[s:s + 500], generator=eg).item()
                  for s in range(0, len(x_test), 500)]
    return model, {"loss_history": history, "metrics": {"heldout_l_simple": float(np.mean(losses))}}


def record(row: dict) -> None:
    rows = json.loads(RUNS_JSON.read_text()) if RUNS_JSON.exists() else []
    if row["is_deployed"]:
        for r in rows:
            if r["model"] == row["model"]:
                r["is_deployed"] = False
    rows.append(row)
    RUNS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RUNS_JSON.write_text(json.dumps(rows, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["vae", "ddpm", "both"], default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="default: 40 (VAE) / 25 (DDPM)")
    ap.add_argument("--latent-dim", type=int, default=4, help="VAE only; 4 is deployed (chosen by FID over 2 / 4 / 16)")
    ap.add_argument("--no-deploy", dest="deploy", action="store_false",
                    help="record the run but do not overwrite models/<model>.pt")
    args = ap.parse_args()
    torch.set_num_threads(THREADS)

    for kind in (["vae", "ddpm"] if args.model == "both" else [args.model]):
        hp = ({"lr": 1e-3, "batch_size": 128, "epochs": args.epochs or 40, "latent_dim": args.latent_dim} if kind == "vae"
              else {"lr": 2e-3, "batch_size": 128, "epochs": args.epochs or 25})
        print(f"training {kind} seed={args.seed} {hp}", flush=True)
        t0, c0 = time.perf_counter(), time.process_time()
        model, out = (train_vae if kind == "vae" else train_ddpm)(args.seed, **hp)
        seconds, cpu_seconds = time.perf_counter() - t0, time.process_time() - c0
        run_name = f"{kind}-s{args.seed}-ep{hp['epochs']}" + (f"-z{args.latent_dim}" if kind == "vae" and args.latent_dim != 16 else "")
        path = (checkpoints.VAE_PATH if kind == "vae" else checkpoints.DDPM_PATH) if args.deploy \
            else ROOT / "models" / "candidates" / f"{run_name}.pt"
        meta = {"run_name": run_name, "seed": args.seed, **hp}
        digest = checkpoints.save(model, path, meta)

        # Sample galleries (and VAE reconstructions) for the README and Evaluation tab.
        if kind == "vae":
            save_grid(vae_sample(model, 64, seed=0), GALLERY_DIR / f"{run_name}-samples.png")
            x = load_split(HELDOUT_DATA)[:32]
            recon, _ = vae_reconstruct(model, x)
            save_grid(torch.cat([x, recon]), GALLERY_DIR / f"{run_name}-reconstructions.png", nrow=8)
        else:
            imgs, _ = ddpm_sample(model, NoiseSchedule(model.cfg), 64, seed=0, steps=100)
            save_grid(imgs, GALLERY_DIR / f"{run_name}-samples.png")

        row = {
            "run_name": run_name, "model": kind, "seed": args.seed, **hp,
            "n_params": n_params(model), "train_data": TRAIN_DATA, "heldout_data": HELDOUT_DATA,
            **out, "checkpoint_sha256": digest, "train_seconds": round(seconds, 1), "cpu_seconds": round(cpu_seconds, 1),
            "threads": THREADS, "torch_version": torch.__version__, "machine": platform.processor() or platform.machine(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "is_deployed": args.deploy,
        }
        record(row)
        print(f"  done in {seconds:.0f}s  {out['metrics']}  sha256={digest[:12]}", flush=True)


if __name__ == "__main__":
    main()
