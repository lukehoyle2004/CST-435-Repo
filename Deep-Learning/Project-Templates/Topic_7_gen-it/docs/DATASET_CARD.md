# Dataset card: GenStudio synthetic shapes

## Summary
28×28 grayscale images of four geometric shapes, generated procedurally by
[`shared/data.py`](../shared/data.py). No image is downloaded, collected or stored: a
split is defined by three parameters `(n_rows, noise, seed)` and regenerated
bit-for-bit wherever it is needed (training, evaluation, tests).

## Why synthetic
- **No people, no copyrighted works, no consent questions.** The ethics discussion in
  the README is about what a generative service *could* be used for. The training data
  itself carries none of those risks.
- **Known ground truth.** Every image's class and generating rule are known. That makes
  failure modes checkable: a sample is either a horizontal bar or it is not.
- **Free-tier friendly.** Nothing to download at build time, and nothing to store.

## Classes and generating rules

| Class | Rule | Free parameters |
|---|---|---|
| horizontal | full-width bar | row 3..24, half-thickness 1..2 |
| vertical | full-height bar | column 3..24, half-thickness 1..2 |
| diagonal | main-diagonal line | half-thickness 1..2 (position fixed) |
| block | filled square | side 6..11, top-left anywhere it fits |

Then Gaussian pixel noise (σ = `noise`) is added and the image is clipped to [0, 1]
and quantised to uint8. The class is drawn uniformly. **The models never see labels**:
both are unconditional. Labels are used only to force a class in the Reconstruct tab.

## Splits

| Split | Used for | n | noise | seed | horizontal / vertical / diagonal / block | mean intensity |
|---|---|---|---|---|---|---|
| train | training both models | 8,000 | 0.05 | 42 | 2061 / 2010 / 1953 / 1976 | 0.126 |
| held-out | held-out losses, FID reference | 2,000 (FID uses the first 1,000) | 0.05 | 4242 | 498 / 482 / 509 / 511 | 0.127 |
| real-2 | FID "real vs real" floor | 1,000 | 0.05 | 777 | 240 / 244 / 276 / 240 | 0.126 |

No held-out image is byte-identical to any training image (checked over all 2,000;
the noise makes exact collisions vanishingly unlikely). The *shapes* do repeat:
there are only two clean diagonal images (thickness 1 or 2), so held-out diagonals
differ from training diagonals only in their noise. That is a property of the task,
not a leak, and it matters when reading the metrics (README, "Evaluation").

## Known limitations
- **Very low diversity per class.** There are exactly 2 clean diagonals, 44 clean
  horizontal and 44 clean vertical bars (22 positions × 2 thicknesses), and 2,299 blocks
  (Σ over sides 6..11 of (28 − side)² positions). A model can score well by
  covering a small set of templates. That is why the evaluation reports a real-vs-real
  FID floor and shows galleries, not only one number.
- **Far from natural images.** The Inception network behind FID and IS was trained on
  ImageNet photographs. On thin bars and squares its features are only loosely
  meaningful (README, "What FID and IS miss here").
- **Noise is part of the distribution.** Real images are not clean: they carry σ = 0.05
  noise, so a model that produces perfectly clean shapes is, strictly, off-distribution.

## Persistence
Only the generating parameters exist in code and in `docs/experiments/runs.json`.
Supabase holds no dataset rows at all: generated *samples* are recorded as a hash plus a
7×7 thumbnail (see README, "Data persisted / not persisted").
