# Individual Contribution: Luke Hoyle

CST-435 / AIT-204 Topic 7, Product 7 "GenStudio" (CLC). Halo Group D2 lists one member, so
every task below was planned, built, tested, deployed and documented by me. The commit
history of `Deep-Learning/Project-Templates/Topic_7_gen-it` records the work phase by phase.

## Key points

- Derived both training objectives from the variational principle in one document
  (`docs/THEORY.md`): the ELBO identity, the KL term as a latent regulariser, the DDPM forward
  and reverse processes, the posterior q(x_{t-1}|x_t, x_0), and the reduction to the
  noise-prediction MSE. Each step is mapped to the line of code that implements it.
- Implemented a VAE (latent size chosen by FID from 2, 4 and 16; 4 deployed) and a DDPM (a 353k-parameter U-Net with timestep embeddings,
  T = 400, and strided sampling for a fraction-of-a-CPU host), both with all randomness drawn
  from seeded generators.
- Trained both offline with seeded, recorded runs (loss curves, held-out metrics, checkpoint
  hashes) and served only hash-verified weights.
- Evaluated with torch-fidelity: FID and IS with percentile-bootstrap intervals, a real-vs-real
  FID floor, an exact sample-space FID that makes the bootstrap affordable (checked against
  torch-fidelity's value), and a reduced reference evaluation that CI reproduces on every push.
- Designed C2PA-style provenance: a signed Ed25519 claim bound to the pixel hash, naming the
  checkpoint and sampler settings, stored in `provenance_manifests` by `sample_id`, and
  verifiable by re-running the sampler.
- Designed the Supabase schema so no table can hold an image (hash + 49-byte thumbnail, enforced
  by CHECK constraints), with RLS limiting the anon key to reads.
- Built the FastAPI service (11 endpoints). It degrades during a Supabase outage (samples still
  answer, flagged unlogged; audit endpoints return 503) and loads models before the first request
  on a cold start.
- Built the Streamlit UI with the seven required tabs, including a Sample Audit view that reads
  Supabase directly with the anon key.
- Wrote the test suite (sample shape, DDPM determinism, manifest schema and tamper-evidence, audit
  and reproduction, outage, cold start, checkpoint integrity, live Supabase round trip) and the CI
  workflow.
- Wrote the README, model card, dataset card, theory derivation, and ethics and worldview
  reflection.

## Every task identified in the project

1. Read the Topic 7 rubric; choose the dataset (synthetic shapes), the two models and the hosting
   constraints; plan the phases.
2. Derive the ELBO and the DDPM loss (`docs/THEORY.md`).
3. Implement the VAE, the noise schedule, the U-Net and the samplers (`src/models.py`).
4. Benchmark U-Net sizes on CPU and pick one that trains in under an hour and samples on Render.
5. Write the seeded training script and the run record (`scripts/train.py`, `docs/experiments/runs.json`).
6. Train and record the deployed VAE and DDPM; save sample and reconstruction galleries.
7. Write the evaluation (`scripts/evaluate.py`): torch-fidelity features, FID/IS, bootstrap, the
   real-vs-real floor, the exact fast FID, and the CI check mode.
8. Design and sign the provenance manifest (`shared/provenance.py`).
9. Author `db/migrations/001_init.sql` (runs, samples, manifests, constraints, RLS).
10. Build the API (`api/main.py`, `api/db.py`), including the outage and cold-start behaviour.
11. Build the Streamlit UI (`ui/app.py`) with the seven tabs.
12. Write the tests and the GitHub Actions workflow.
13. Create the Supabase project tables, publish the runs, and run the live round-trip test.
14. Deploy the API to Render and the UI to Streamlit Community Cloud; set the secrets.
15. Write the README, model card, dataset card and ethics reflection.
16. Record the video walkthrough.
