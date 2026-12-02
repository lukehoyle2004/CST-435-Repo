"""FID and Inception Score for the deployed VAE and DDPM, with bootstrap intervals.

    python -m scripts.evaluate            # full evaluation -> docs/experiments/evaluation.json
    python -m scripts.evaluate --check    # CI: re-run the small reference evaluation and compare

Method (written up in the README, "Evaluation methodology"):
* Generated: N = 1000 images from each deployed model, seeds fixed (DDPM: 100 strided steps).
* Real: N held-out images (seed 4242, never trained on) as the FID reference, and
  a SECOND independent real set (seed 777) scored the same way. FID(real2, real)
  is the floor a perfect generator would get at this N -- without it, a FID of
  "12" has no meaning.
* Features: torch-fidelity's Inception-v3 (``inception-v3-compat``, the same
  network and resizing as the original TF FID). Grayscale 28x28 images are
  repeated to 3 channels; torch-fidelity resizes them to 299x299.
* FID from the 2048-d pool features, IS from the unbiased logits (10 splits),
  both with torch-fidelity's own metric functions.
* 95% intervals: percentile bootstrap, resampling the generated (and real)
  feature rows with replacement. Bootstrap FID is biased upward (duplicates
  shrink the covariance), so the interval says how much the number moves with
  the sample, not where the "true" FID lies.

The --check mode runs ``torch_fidelity.calculate_metrics`` end to end on a small,
fixed reference set and fails if it drifts from the recorded value by more than
the tolerance: the metric is reproduced on every CI run, not just quoted.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_fidelity
from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric
from torch_fidelity.metric_isc import isc_features_to_metric
from torch_fidelity.utils import create_feature_extractor, get_featuresdict_from_dataset

from shared.data import generate_images
from src import checkpoints
from src.images import to_uint8
from src.models import ddpm_sample, vae_sample

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "experiments" / "evaluation.json"
REAL = {"noise": 0.05, "seed": 4242}       # = scripts/train.py HELDOUT_DATA
REAL2 = {"noise": 0.05, "seed": 777}
DDPM_STEPS = 100
CI = {"n": 200, "ddpm_steps": 50, "tolerance_rel": 0.10}
FEATURES = ["2048", "logits_unbiased"]


class U8Dataset(torch.utils.data.Dataset):
    """uint8 [N,28,28] -> items of uint8 [3,28,28], the input torch-fidelity expects."""

    def __init__(self, imgs: np.ndarray):
        self.t = torch.from_numpy(np.ascontiguousarray(imgs))

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        return self.t[i].unsqueeze(0).repeat(3, 1, 1)


def real_images(n: int, spec: dict) -> np.ndarray:
    return generate_images(n, noise=spec["noise"], seed=spec["seed"])[0]


def run_checkpoint(run: dict) -> Path:
    """Where a recorded run's weights live: models/<model>.pt if deployed, else models/candidates/."""
    if run["is_deployed"]:
        return checkpoints.VAE_PATH if run["model"] == "vae" else checkpoints.DDPM_PATH
    return ROOT / "models" / "candidates" / f"{run['run_name']}.pt"


def generated_images(model: str, n: int, steps: int = DDPM_STEPS, batch: int = 100,
                     vae_run: dict | None = None) -> tuple[np.ndarray, float]:
    """n images from a checkpoint (default: the deployed one), seeds 0, 1, 2, ... per batch.
    Returns (images, ms per image)."""
    t0 = time.perf_counter()
    out = []
    if model == "vae":
        if vae_run is None:
            vae, _, _ = checkpoints.load_vae()
        else:
            vae, _, _ = checkpoints.load_vae(run_checkpoint(vae_run), expected_sha256=vae_run["checkpoint_sha256"])
        for b in range(0, n, batch):
            out.append(to_uint8(vae_sample(vae, min(batch, n - b), seed=b // batch)))
    else:
        unet, sched, _, _ = checkpoints.load_ddpm()
        for b in range(0, n, batch):
            imgs, _ = ddpm_sample(unet, sched, min(batch, n - b), seed=b // batch, steps=steps)
            out.append(to_uint8(imgs))
            print(f"    ddpm {b + batch}/{n}", flush=True)
    return np.concatenate(out), (time.perf_counter() - t0) * 1000 / n


def features(imgs: np.ndarray, extractor) -> dict:
    return get_featuresdict_from_dataset(U8Dataset(imgs), extractor, batch_size=100, cuda=False,
                                         save_cpu_ram=True, verbose=False)


def fid(f_gen: torch.Tensor, f_real: torch.Tensor) -> float:
    return float(fid_statistics_to_metric(fid_features_to_statistics(f_gen), fid_features_to_statistics(f_real),
                                          False)["frechet_inception_distance"])


def isc(logits: torch.Tensor) -> float:
    return float(isc_features_to_metric(logits, splits=10)["inception_score_mean"])


def fast_fid(x_gen: np.ndarray, x_real: np.ndarray) -> float:
    """The same FID, computed in sample space instead of feature space.

    FID = |mu_g - mu_r|^2 + tr S_g + tr S_r - 2 tr sqrt(S_g S_r). With centred
    feature matrices X (n x 2048) and S = X^T X / (n - 1), the non-zero
    eigenvalues of S_g S_r are those of K K^T for K = X_g X_r^T, so
    tr sqrt(S_g S_r) = (sum of singular values of K) / sqrt((n_g - 1)(n_r - 1)).
    That is one n x n SVD instead of a 2048 x 2048 matrix square root -- exact,
    and fast enough to bootstrap. full() checks it against torch-fidelity's value.
    """
    xg = x_gen - x_gen.mean(0)
    xr = x_real - x_real.mean(0)
    ng, nr = len(xg), len(xr)
    tr_cross = np.linalg.svd(xg @ xr.T, compute_uv=False).sum() / np.sqrt((ng - 1) * (nr - 1))
    diff = x_gen.mean(0) - x_real.mean(0)
    return float(diff @ diff + (xg * xg).sum() / (ng - 1) + (xr * xr).sum() / (nr - 1) - 2 * tr_cross)


def bootstrap(f_gen: dict, f_real: dict, n_resamples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    fids, iscs = [], []
    g64, r64 = f_gen["2048"].double().numpy(), f_real["2048"].double().numpy()
    n_g, n_r = len(g64), len(r64)
    for _ in range(n_resamples):
        ig = rng.integers(0, n_g, n_g)
        ir = rng.integers(0, n_r, n_r)
        fids.append(fast_fid(g64[ig], r64[ir]))
        iscs.append(isc(f_gen["logits_unbiased"][torch.from_numpy(ig)]))
    return {"fid_ci": [float(np.percentile(fids, 2.5)), float(np.percentile(fids, 97.5))],
            "isc_ci": [float(np.percentile(iscs, 2.5)), float(np.percentile(iscs, 97.5))]}


def ci_reference() -> dict:
    """The small end-to-end evaluation CI repeats: torch_fidelity.calculate_metrics on fixed inputs."""
    real = U8Dataset(real_images(CI["n"], REAL))
    out = {}
    for model in ("vae", "ddpm"):
        imgs, _ = generated_images(model, CI["n"], steps=CI["ddpm_steps"])
        m = torch_fidelity.calculate_metrics(input1=U8Dataset(imgs), input2=real, cuda=False, fid=True, isc=True,
                                             isc_splits=10, batch_size=100, save_cpu_ram=True, cache=False,
                                             verbose=False)
        out[model] = {"fid": round(float(m["frechet_inception_distance"]), 3),
                      "isc": round(float(m["inception_score_mean"]), 4)}
    return out


def full(n: int, n_resamples: int) -> dict:
    torch.set_num_threads(8)
    extractor = create_feature_extractor("inception-v3-compat", FEATURES, cuda=False)
    print("features: real (reference)", flush=True)
    f_real = features(real_images(n, REAL), extractor)
    print("features: real (second set)", flush=True)
    f_real2 = features(real_images(n, REAL2), extractor)
    all_runs = json.loads((ROOT / "docs/experiments/runs.json").read_text())
    runs = {r["model"]: r for r in all_runs if r["is_deployed"]}
    results = {}
    sets = {"real (independent set)": (f_real2, None, None)}
    print("sampling: ddpm", flush=True)
    imgs, ms = generated_images("ddpm", n)
    sets["ddpm"] = (features(imgs, extractor), ms, runs["ddpm"])
    # Every VAE run whose checkpoint is on disk: the deployed one and the latent-size ablation.
    for r in all_runs:
        if r["model"] == "vae" and run_checkpoint(r).exists():
            print(f"sampling: {r['run_name']}", flush=True)
            imgs, ms = generated_images("vae", n, vae_run=r)
            sets[f"vae:{r['run_name']}"] = (features(imgs, extractor), ms, r)
    for name, (f_gen, ms, run) in sets.items():
        print(f"metrics + bootstrap: {name}", flush=True)
        r = {"fid": fid(f_gen["2048"], f_real["2048"]), "isc": isc(f_gen["logits_unbiased"]),
             **bootstrap(f_gen, f_real, n_resamples, seed=0)}
        exact = fast_fid(f_gen["2048"].double().numpy(), f_real["2048"].double().numpy())
        assert abs(exact - r["fid"]) <= 1e-3 * max(1.0, r["fid"]), (exact, r["fid"])  # the bootstrap's FID is torch-fidelity's
        if run is not None:
            r["ms_per_image"] = round(ms, 2)
            r["run_name"] = run["run_name"]
            r["checkpoint_sha256"] = run["checkpoint_sha256"]
            if run["model"] == "vae":
                r["latent_dim"] = run.get("latent_dim", 16)
                r["heldout_elbo"] = run["metrics"]["heldout_elbo"]
        results[name] = r
    # "models" holds the deployed pair (what the API serves); "vae_ablation" every VAE run.
    vae_ablation = {k.split(":", 1)[1]: v for k, v in results.items() if k.startswith("vae:")}
    models = {"vae": vae_ablation[runs["vae"]["run_name"]], "ddpm": results["ddpm"],
              "real (independent set)": results["real (independent set)"]}
    print("CI reference (calculate_metrics end to end)", flush=True)
    return {
        "n_samples": n, "n_real": n, "real_reference": REAL, "real_second_set": REAL2, "ddpm_steps": DDPM_STEPS,
        "feature_extractor": "inception-v3-compat", "isc_splits": 10,
        "torch_fidelity_version": torch_fidelity.__version__, "torch_version": torch.__version__,
        "bootstrap": {"n_resamples": n_resamples, "level": 0.95, "method": "percentile"},
        "models": models,
        "vae_ablation": vae_ablation,
        "ci_reference": {**CI, "values": ci_reference()},
    }


def check() -> int:
    rec = json.loads(OUT.read_text())["ci_reference"]
    got = ci_reference()
    ok = True
    for model, want in rec["values"].items():
        for k in ("fid", "isc"):
            rel = abs(got[model][k] - want[k]) / max(abs(want[k]), 1e-9)
            status = "ok" if rel <= rec["tolerance_rel"] else "DRIFT"
            ok &= status == "ok"
            print(f"{model:5s} {k:4s} recorded {want[k]:9.3f}  reproduced {got[model][k]:9.3f}  ({rel:.1%}) {status}")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--resamples", type=int, default=100)
    ap.add_argument("--ci-reference-only", action="store_true",
                    help="recompute only the CI reference block (after changing the deployed checkpoint)")
    args = ap.parse_args()
    if args.check:
        sys.exit(check())
    if args.ci_reference_only:
        rec = json.loads(OUT.read_text())
        rec["ci_reference"] = {**CI, "values": ci_reference()}
        OUT.write_text(json.dumps(rec, indent=2) + "\n")
        print(rec["ci_reference"])
        return
    result = full(args.n, args.resamples)
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    if "reading" in prev:
        result["reading"] = prev["reading"]  # the human interpretation, written after looking at the numbers
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for name, r in {**result["models"], **{f"ablation {k}": v for k, v in result["vae_ablation"].items()}}.items():
        print(f"{name:24s} FID {r['fid']:7.2f} [{r['fid_ci'][0]:.2f}, {r['fid_ci'][1]:.2f}]   "
              f"IS {r['isc']:.3f} [{r['isc_ci'][0]:.3f}, {r['isc_ci'][1]:.3f}]")


if __name__ == "__main__":
    main()
