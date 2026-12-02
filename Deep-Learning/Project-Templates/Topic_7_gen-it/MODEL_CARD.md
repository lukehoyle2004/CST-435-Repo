# Model card: GenStudio VAE and DDPM

## Model details

| | VAE | DDPM |
|---|---|---|
| Type | Variational autoencoder, Bernoulli decoder | Denoising diffusion probabilistic model, ε-prediction |
| Architecture | MLP 784→400→200→(μ, log σ²) ∈ ℝ⁴; decoder 4→200→400→784 (logits). Latent size chosen by FID from 2 / 4 / 16 | U-Net: 28×28 → 14×14 → 7×7 → back, 16/32/64 channels, residual blocks (GroupNorm, SiLU), sinusoidal timestep embedding, skip connections |
| Parameters | 791,592 | 353,425 |
| Objective | −ELBO = reconstruction BCE + KL(q(z\|x) ‖ N(0, I)) | L_simple = E‖ε − ε_θ(x_t, t)‖², T = 400, linear β (2.5e-4 → 0.05) |
| Training | 40 epochs, Adam (lr 1e-3), batch 128, seed 0 | 25 epochs, Adam with one-cycle schedule (peak 2e-3), batch 128, grad-norm clip 1.0, seed 0 |
| Sampling | z ~ N(0, I), one decoder pass | ancestral DDPM sampling over 10–400 strided steps (default 50), σ²_t = β_t |
| Deployed checkpoint | `models/vae.pt`, run `vae-s0-ep40-z4`, sha256 `e25dc3383ad2a7cd6675da2b9bc43070fcc08c0daf143ab6555691d4dc7594c9` | `models/ddpm.pt`, run `ddpm-s0-ep25`, sha256 `acfefd1c163ec1fdfbce61b03330d941fab01f01f18f187548c3c4ddd6086a52` |
| Framework | PyTorch 2.15 (CPU) | PyTorch 2.15 (CPU) |

Derivations of both objectives: [docs/THEORY.md](docs/THEORY.md). Every training run
(hyperparameters, loss curve, held-out metrics, wall time, checkpoint hash) is recorded in
`docs/experiments/runs.json` and in the Supabase table `gs_runs`.

## Intended use

- **Teaching and demonstration**: comparing a latent-variable model with a diffusion model
  on the same data, and showing what signed provenance can and cannot establish.
- **Not intended** for generating any image meant to be taken as real, or as a component of
  a production image service without the governance measures in [docs/ETHICS.md](docs/ETHICS.md).

## Training data

Synthetic 28×28 shapes (horizontal bar, vertical bar, diagonal line, filled block) with
σ = 0.05 pixel noise: 8,000 training images (seed 42), 2,000 held-out (seed 4242). There are
no people and no real photographs. Details and limitations are in the
[dataset card](docs/DATASET_CARD.md). Both models are **unconditional**: they never see
labels, and you cannot ask for a class.

## Evaluation

1,000 generated vs 1,000 held-out real images, torch-fidelity `inception-v3-compat`,
95% percentile-bootstrap intervals (100 resamples). Full method and caveats: README,
"Evaluation methodology".

| | FID ↓ | IS | Held-out | Sampling / image (CPU) |
|---|---|---|---|---|
| real vs real (floor) | 5.29 | 3.155 | | |
| **DDPM** (100 steps) | **12.67** [14.22, 18.62] | 3.186 [3.08, 3.26] | L_simple 0.0207 | 168 ms |
| **VAE** (4-d) | **181.18** [182.03, 189.01] | 2.857 [2.77, 2.94] | ELBO −93.97 nats, pixel MSE 0.0032 | 0.09 ms |

The DDPM is close to the real-vs-real floor. The VAE reconstructs well but its prior
samples often blend shapes (holes in the aggregate posterior), which FID punishes and the
galleries show. Treat IS as uninformative on this data.

## Limitations

- **Toy domain.** These models draw four kinds of shape. Nothing here says how either
  architecture would do on natural images. The point is the comparison and the provenance
  pipeline.
- **FID and IS are imperfect here.** Their Inception features come from ImageNet photos (see
  README, "What FID and IS miss here"). Read them next to the real-vs-real floor and the
  galleries.
- **VAE prior samples are unreliable.** Codes for the four shape families form separate
  clusters, and sampling N(0, I) often lands between them, giving crossed bars and blobs.
  The 4-d bottleneck and per-pixel independent decoder also average away the σ = 0.05 noise
  and soften edges.
- **DDPM speed/quality trade-off.** Fewer reverse steps are faster and noisier. On Render's
  free CPU, large batches with many steps take tens of seconds.
- **Reproduction is per-platform.** Fixed-seed sampling is bit-identical on the same torch
  build and CPU, which is enough for the issuing service to re-verify its own manifests, but
  not a cross-machine guarantee.

## Provenance

Every generated image is issued with a signed C2PA-style manifest naming the checkpoint
sha256 above and the sampling seed, batch, index and steps. What that proves and what it
does not: README, "What the manifest proves".

## Ethical considerations

See [docs/ETHICS.md](docs/ETHICS.md): fabricated photographic evidence as the named harm,
provenance and watermarking with their limits, governance mitigations, and a reflection on
stewardship.
