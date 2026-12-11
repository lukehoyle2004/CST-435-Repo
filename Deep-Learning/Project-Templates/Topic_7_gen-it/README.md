# GenStudio: a Generative Sampling Service with a Provenance Story

## Product pitch

Generative models can now produce an image nobody photographed, in milliseconds,
from a seed. GenStudio is a small, complete version of such a service, built to
answer the two questions every generative product should be able to answer:

1. **How good are the samples, compared honestly?** Two generative models, a
   **variational autoencoder** and a **denoising diffusion model (DDPM)**, are trained on
   the same data and compared side by side. The comparison uses **FID and Inception
   Score** with bootstrap intervals, a real-vs-real floor that gives the numbers meaning,
   and galleries for what the numbers miss.
2. **Where did this image come from?** Every image the service emits gets a **signed,
   C2PA-style provenance manifest**. The manifest declares the image AI-generated, binds
   to the hash of its exact pixels, and names the checkpoint and seed. It is stored by
   `sample_id`, and the **Sample Audit** view can verify any past sample and *re-generate
   it* to prove the claim. The database never holds an image: only hashes and 7×7
   thumbnails.

## Live deployment

| Tier | Platform | URL |
|------|----------|-----|
| **Source code** | GitHub | https://github.com/lukehoyle2004/CST-435-Repo/tree/main/Deep-Learning/Project-Templates/Topic_7_gen-it |
| **UI** | Streamlit Community Cloud | https://genstudio-luke.streamlit.app |
| **API** | Render (FastAPI) | https://genstudio-api.onrender.com · [`/docs`](https://genstudio-api.onrender.com/docs) · [`/healthz`](https://genstudio-api.onrender.com/healthz) |
| **Data** | Supabase (Postgres) | https://wsapbpezfcbiiaqhtxre.supabase.co (project `genstudio`; tables `gs_runs`, `gs_samples`, `provenance_manifests`) |
| **Video walkthrough** | YouTube | https://youtu.be/IDcDRs48v-E |

| Document | |
|---|---|
| ELBO and DDPM derivations | [docs/THEORY.md](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/docs/THEORY.md) |
| Model card | [MODEL_CARD.md](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/MODEL_CARD.md) |
| Dataset card | [docs/DATASET_CARD.md](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/docs/DATASET_CARD.md) |
| Ethics and worldview reflection | [docs/ETHICS.md](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/docs/ETHICS.md) |
| Individual contribution | [docs/CONTRIBUTION.md](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/docs/CONTRIBUTION.md) |

## Architecture

```
┌────────────────────────┐  HTTPS/JSON  ┌──────────────────────────────┐  service-role  ┌───────────────────────┐
│ Streamlit Cloud (UI)   │ ───────────► │ FastAPI on Render            │ ─────────────► │ Supabase              │
│ 7 tabs, no torch,      │              │ VAE + DDPM (verified hashes) │                │ gs_runs               │
│ no write access        │              │ Ed25519 signing key (secret) │                │ gs_samples (hash+7×7) │
│                        │ ◄─ anon key, read-only: Sample Audit ─────────────────────────│ provenance_manifests  │
└────────────────────────┘              └──────────────────────────────┘                └───────────────────────┘
        offline: scripts/train.py → models/*.pt + runs.json · scripts/evaluate.py → evaluation.json · scripts/publish_runs.py → gs_runs
```

- **Training is offline.** A DDPM takes about an hour of CPU to train, and Render's free
  instance has a fraction of one CPU. `scripts/train.py` trains with fixed seeds and
  records every run (hyperparameters, loss curve, held-out metrics, checkpoint sha256).
  The ~2.5 MB of checkpoints are committed, so the Render build is a plain `pip install`.
- **The API refuses unknown weights.** At startup it loads both checkpoints and checks
  their sha256 against the deployed runs in `docs/experiments/runs.json`. Every manifest
  names those hashes.
- **The UI is a thin client.** Images arrive as base64 PNGs. Its only direct database
  access is the read-only Sample Audit query.

## The two models

| | VAE | DDPM |
|---|---|---|
| Network | MLP 784→400→200→(μ, log σ²) ∈ ℝ⁴ → 200→400→784 (latent size chosen by FID from 2 / 4 / 16) | U-Net 28→14→7→14→28, 16/32/64 channels, sinusoidal timestep embedding, GroupNorm + SiLU residual blocks |
| Parameters | 791,592 | 353,425 |
| Objective | −ELBO = BCE + KL | L_simple (noise-prediction MSE), T = 400 |
| Training | 40 epochs, Adam 1e-3, batch 128 | 25 epochs, Adam + one-cycle (peak 2e-3), batch 128, grad-clip 1 |
| Sampling | one decoder pass | 10–400 strided reverse steps (default 50) |

Why each choice, and the derivation of both objectives: [docs/THEORY.md](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/docs/THEORY.md).

## Endpoints

| Method | Path | What it does |
|---|---|---|
| POST | `/sample_vae` | `{seed, n≤64}` → images + signed manifests, persisted as hash + thumbnail |
| POST | `/sample_ddpm` | `{seed, n≤32, steps 10..400, trajectory}` → the same, plus optional reverse-chain snapshots |
| POST | `/reconstruct` | VAE encode → decode of fresh inputs, with per-image MSE |
| POST | `/forward_process` | x_t at several t, for the Concepts tab |
| GET | `/evaluation` | FID / IS results and all training runs (Supabase, else the repo record) |
| GET | `/samples` | recent samples (hash + thumbnail), filter by model |
| GET | `/samples/{sample_id}?reproduce=true` | the stored manifest, verified; optionally re-generated and compared |
| POST | `/provenance/verify` | verify any manifest, optionally against the hash of pixels you hold |
| GET | `/provenance/public_key` | the service's Ed25519 public key and key id |
| GET | `/healthz`, `/version` | status (degrades, never crashes) and served checkpoint hashes |

## Evaluation methodology

**Setup** ([`scripts/evaluate.py`](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/scripts/evaluate.py), results in
[`docs/experiments/evaluation.json`](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/docs/experiments/evaluation.json)):

- **Generated:** 1,000 images per model from the deployed checkpoints, with fixed seeds
  (DDPM: 100 strided reverse steps).
- **Reference:** 1,000 held-out real images (seed 4242, never trained on).
- **Floor:** a *second, independent* set of 1,000 real images (seed 777), scored exactly
  like a model. FID(real₂, real) is what a perfect generator would get at this sample
  size. Without it, an FID number has no scale.
- **Features:** torch-fidelity 0.4.0, `inception-v3-compat` (the original TF-FID Inception,
  same resizing). Grayscale is repeated to 3 channels and resized to 299×299.
- **Metrics:** FID from the 2048-d pool features. IS from the unbiased logits, 10 splits.
  Both use torch-fidelity's own metric functions.
- **95% intervals:** percentile bootstrap, 100 resamples of the generated and reference
  features. To make 100 FIDs affordable, each resample uses an exact sample-space identity
  (one 1000×1000 SVD instead of a 2048×2048 matrix square root). The script asserts that
  it equals torch-fidelity's FID on the full sample.
- **Hardware:** CPU only (8 threads), torch 2.15.0+cpu.

### Results

| Model | FID ↓ | FID 95% CI | IS | IS 95% CI | Held-out ELBO | Sampling time / image |
|---|---|---|---|---|---|---|
| *real vs real (floor)* | *5.29* | *[8.00, 9.74]* | *3.155* | *[3.10, 3.23]* | | |
| **DDPM** (deployed, 100 steps) | **12.67** | [14.22, 18.62] | 3.186 | [3.08, 3.26] | L_simple 0.0207 | 168 ms |
| **VAE, 4-d latent** (deployed) | **181.18** | [182.03, 189.01] | 2.857 | [2.77, 2.94] | −93.97 | 0.09 ms |
| VAE, 2-d latent | 190.45 | [188.70, 200.21] | 2.496 | [2.41, 2.59] | −107.78 | 0.10 ms |
| VAE, 16-d latent | 219.80 | [219.10, 228.31] | 3.054 | [2.93, 3.14] | −94.32 | 0.08 ms |

Galleries of 64 samples per model (seed 0) are in `docs/experiments/galleries/` and in
the Evaluation tab, next to the VAE reconstructions.

### Reading the numbers

- **The DDPM is near the floor, and the VAEs are not close.** 12.7 against a floor of 5.3,
  versus 181–220. The gap is 15× wider than any interval, so the ranking is not a sampling
  accident. The galleries agree: DDPM samples are clean bars, diagonals and blocks, even
  reproducing the data's noise texture.
- **The VAE's problem is the prior, not the decoder.** The same VAE *reconstructs* held-out
  images almost perfectly (pixel MSE 0.003), but samples from the prior include crossed
  bars and blobs. The data comes in four separate shape families, so the encoder's codes
  form separate clusters, and N(0, I) puts probability mass *between* them. Decoding those
  in-between codes blends shapes: the "holes in the aggregate posterior" failure. The
  DDPM has no single global latent to leave holes in.
- **Latent size trades likelihood against samples, and the deployed VAE was chosen by
  FID.** 16-d gives the best reconstructions but the worst samples. Its extra dimensions
  give the encoder room to spread the clusters apart, so more of the prior lands in
  holes. 2-d gives coherent single shapes but blurry blocks and a much worse ELBO
  (−107.8). 4-d has the best FID *and* the best held-out ELBO, so it is deployed
  (`scripts/promote.py`). The other two stay in `runs.json` as the ablation.
- **The DDPM is about 1,900× slower to sample.** 168 ms vs 0.09 ms per image on this CPU,
  because 100 U-Net passes replace one decoder pass. That cost is why the API defaults to
  50 steps and caps DDPM batches at 32.

### What FID and IS miss here (failure modes in this dataset's context)

- **Inception has never seen a bar.** Both metrics use features from an ImageNet
  classifier, and on 28×28 synthetic shapes resized to 299×299 those features are only
  loosely tied to what makes a sample correct. FID still ranks the models sensibly here,
  because the differences are gross. It could not distinguish a slightly-too-thick bar from
  a correct one.
- **IS is close to meaningless on this data.** Real data scores 3.16. The 16-d VAE, whose
  samples include tangled multi-bar images, scores 3.05, higher than the cleaner 2-d VAE
  (2.50). IS rewards images that Inception classifies confidently and variedly as ImageNet
  objects, and it never looks at the real data at all. It is reported because the rubric
  asks for it, not because it should decide anything.
- **FID is biased at small n, so we report the floor.** Even two sets of *real* images get
  FID 5.3 at n = 1,000. Comparing against zero would misread the DDPM's 12.7.
- **FID cannot see memorisation.** A model that replayed training images would score near
  the floor. This dataset has only 2 distinct clean diagonals and 44 clean bars per
  orientation (dataset card), so "copying" and "generalising" are hard to tell apart. FID
  would not tell you either way.
- **FID cannot see mode-specific failures.** One number summarises all four classes. A
  model that never drew diagonals could still score well if the other classes were good.
  The galleries are the check.
- **The bootstrap interval is shifted.** Resampling duplicates rows, which shrinks the
  covariance and pushes bootstrap FIDs above the point estimate, so the intervals do not
  contain it. Read the interval's *width* (≈ 2 for the floor, 4 for the DDPM, 7–12 for the
  VAEs) as the sampling noise, not as bounds on a "true" FID.

**Reproduced in CI.** `python -m scripts.evaluate --check` re-runs a 200-sample version
end to end with `torch_fidelity.calculate_metrics` and fails if FID or IS drifts more than
10% from the recorded reference. Locally it reproduces the recorded values exactly.

## What the manifest proves (and does not)

A manifest is a JSON claim modelled on C2PA: `claim_generator`, a hard binding
(`asset.pixel_sha256`), a `c2pa.actions` assertion (`c2pa.created`, digital source type
`trainedAlgorithmicMedia`), and GenStudio assertions for the model (run name and
**checkpoint sha256**) and the sampling settings (**seed, batch size, index, steps**). The
service signs the canonical form (sorted keys, no whitespace) with Ed25519. Sorting the
keys matters: Postgres `jsonb` reorders keys on storage, and the signature still has to
verify on what comes back.

**A valid manifest proves:**
- this service, holding this key, issued this claim, and no byte of it has changed since;
- the claim is about exactly one image, the one whose pixels hash to `pixel_sha256`;
- the image can be reproduced: the Sample Audit tab re-runs the named checkpoint with the
  named seed, batch and steps and gets the same hash back. Because sampling is a pure
  function of those inputs, the manifest is *checkable*, not just asserted.

**It does not prove:**
- **Anything about an image without its manifest.** Stripping the manifest leaves
  nothing, so "no manifest" never means "real photograph".
- **Anything about a modified copy.** A crop, a re-encode or a screenshot changes the
  hash. The binding breaks rather than bends.
- **That the signer is honest.** A signature identifies the signer. `/provenance/verify`
  separates "signature valid" from "signed by this service's key" because anyone can
  sign a forged claim with their own key (tested).
- **Reproduction across machines.** Bit-identical re-generation is guaranteed on the same
  torch build and CPU. A different CPU can change the last bits of a float and therefore
  the hash, which is why reproduction is checked by the service that issued the claim.
- **Anything about the training data** beyond what the model and dataset cards say.

Differences from real C2PA, and why: real C2PA embeds the manifest in the file with an
X.509 certificate chain. GenStudio never stores the file, so it keeps manifests in
`provenance_manifests` keyed by `sample_id` and publishes a bare public key at
`/provenance/public_key`. The JSON follows the C2PA claim structure, so moving to the
`c2pa` SDK would be mechanical.

## Data persisted / not persisted

| Data | Persisted? | Where |
|---|---|---|
| Generated image pixels | **Never** | returned once in the HTTP response, then gone |
| sha256 of each generated image's pixels | Yes | `gs_samples.pixel_sha256`, and in the manifest |
| 7×7 thumbnail (4× average-pool, 49 bytes) | Yes | `gs_samples.thumb_b64` (CHECK: exactly 68 base64 chars) |
| Seed, batch size, index, steps, model, run name | Yes | `gs_samples`, and in the manifest |
| Signed provenance manifest | Yes | `provenance_manifests.manifest` (jsonb), by `sample_id` |
| Training runs: hyperparameters, loss curves, metrics, FID/IS, checkpoint hash | Yes | `gs_runs` (and `docs/experiments/runs.json`) |
| Training / evaluation images | **Never** | regenerated from `(n, noise, seed)` when needed |
| Model weights | In the repo, not the database | `models/*.pt`, identified by sha256 |
| Signing private key | **Never** in code, repo or database | Render secret `GENSTUDIO_SIGNING_KEY` |
| User identity, IP addresses | Not collected | |

**Hash vs thumbnail policy.** The hash is what makes the record *useful*: it identifies one
exact image, and the audit and incident paths look images up by it
(`gs_samples_pixel_sha256` index). The thumbnail is what makes it *human*: enough to tell
a bar from a block in the audit list. It is far too coarse to reconstruct the image
(16 pixels averaged into 1), and the schema rejects anything bigger. Nothing between the
two is stored. The database schema makes this a guarantee, not a convention: no column
can hold an image.

**Row-level security.** The API writes with the service-role key. The anon key (shipped to
the browser) can only `SELECT` the three tables, because a provenance record is meant to be
public and none of them contains pixels.

## Ethics

A named harm (fabricated photographic evidence), the technical mitigations GenStudio
builds and their limits, watermarking and why it is described rather than built,
governance measures, and a Christian-worldview reflection on stewardship:
**[docs/ETHICS.md](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/docs/ETHICS.md)**.

## Run locally

```bash
cd Deep-Learning/Project-Templates/Topic_7_gen-it
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt
cp .env.example .env && python -m scripts.new_signing_key   # paste the key into .env
uvicorn api.main:app --reload                               # http://localhost:8000/docs
# second terminal
pip install -r ui/requirements.txt
cp ui/.streamlit/secrets.toml.example ui/.streamlit/secrets.toml   # API_URL = "http://localhost:8000"
streamlit run ui/app.py
```

Re-train or re-evaluate (both are recorded, both are seeded):

```bash
python -m scripts.train                 # ~1 h on 8 CPU threads; overwrites models/*.pt and appends runs.json
python -m scripts.evaluate              # FID / IS, ~30 min (Inception on CPU)
python -m scripts.publish_runs          # sync runs + FID/IS to Supabase
```

## Deploy

1. **Supabase:** create a project → SQL Editor → run `db/migrations/001_init.sql`. Put the URL
   and service-role key in `.env`, then run `python -m scripts.publish_runs`.
2. **Render:** New → Blueprint → this repository (`render.yaml`, root
   `Deep-Learning/Project-Templates/Topic_7_gen-it`). Set `SUPABASE_URL`,
   `SUPABASE_SERVICE_KEY` and `GENSTUDIO_SIGNING_KEY` as secrets. `/healthz` reports
   `degraded` until all three work.
3. **Streamlit Community Cloud:** new app → `Deep-Learning/Project-Templates/Topic_7_gen-it/ui/app.py`.
   In Secrets, set `API_URL`, `SUPABASE_URL` and `SUPABASE_ANON_KEY` (the anon key, never the
   service key).

## Tests and CI

`pytest -q` runs the API against the **real committed checkpoints**, with Supabase replaced
by an in-memory store that enforces the migration's CHECK constraints:

| File | What it pins down |
|---|---|
| `test_sampling.py` | sample shape and count; the hash is of exactly the returned pixels; persistence is hash + 49-byte thumbnail only; samples look like the data; out-of-range requests are rejected |
| `test_determinism.py` | **`/sample_ddpm` is deterministic under a fixed seed**; seed and steps change the output; the sampler never touches the global RNG |
| `test_manifest.py` | **manifest schema**; signature verifies; any edit breaks it; key order (jsonb) does not; a forged manifest is "valid" but not ours; the pixel binding |
| `test_audit.py` | retrieve by `sample_id`, verify and **re-generate** (VAE and DDPM); a tampered stored manifest is caught; 404/422 |
| `test_outage.py` | **Supabase down**: sampling still answers (`logged: false`), audit is 503 without leaking internals, evaluation falls back to the repo, health is degraded; **cold start** loads the models before the first request |
| `test_checkpoints.py` | committed weights match their recorded runs; tampered weights are refused |
| `test_supabase_roundtrip.py` | live: sample → `gs_samples` + `provenance_manifests` → read back → verify → re-generate → delete (cascade). Skips without credentials |

GitHub Actions (`.github/workflows/genstudio-tests.yml`) runs the suite on every push, then
**reproduces the FID/IS reference evaluation** with `torch_fidelity.calculate_metrics` and
fails if it drifts more than 10% from the recorded value.

## Repository map

```
api/main.py            FastAPI service: sampling, manifests, audit, outage behaviour
api/db.py              all Supabase access (service-role key)
src/models.py          VAE, noise schedule, U-Net, losses, samplers
src/checkpoints.py     save / load / hash-verify checkpoints
src/images.py          uint8, pixel hash, 7×7 thumbnail, PNG, galleries
shared/provenance.py   C2PA-style manifest: build, sign (Ed25519), verify, schema
shared/schemas.py      the API contract (pydantic)
shared/data.py         the synthetic dataset generator
scripts/train.py       seeded offline training → models/, runs.json, galleries
scripts/evaluate.py    FID / IS with torch-fidelity, bootstrap, CI check
scripts/publish_runs.py, scripts/new_signing_key.py
ui/app.py              Streamlit: the seven tabs
db/migrations/001_init.sql
docs/                  THEORY, DATASET_CARD, ETHICS, CONTRIBUTION, experiments/
tests/                 see "Tests and CI"
```

## Individual contribution (Luke Hoyle)

Halo Group D2 lists one member: every part of GenStudio was designed, built, tested,
deployed and documented by me. The full task list is in
[docs/CONTRIBUTION.md](https://github.com/lukehoyle2004/CST-435-Repo/blob/main/Deep-Learning/Project-Templates/Topic_7_gen-it/docs/CONTRIBUTION.md).
