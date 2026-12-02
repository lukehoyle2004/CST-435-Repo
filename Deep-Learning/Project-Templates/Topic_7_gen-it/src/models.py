"""The two generative models GenStudio compares: a VAE and a DDPM.

Both learn p(x) over the same 28x28 synthetic shapes (shared/data.py) and both
are trained by maximising (a bound on) the evidence log p(x); docs/THEORY.md
derives the two objectives side by side. They differ in WHERE the latent lives:

* VAE  -- one low-dimensional latent z, an amortised encoder q(z|x) and a
          decoder p(x|z). Training loss = reconstruction BCE + KL(q(z|x) || N(0,I)).
          Sampling is one decoder pass.
* DDPM -- the latents are x_1..x_T, noisier copies of x with the same shape.
          The forward process q(x_t|x_{t-1}) is fixed Gaussian noise; the network
          eps_theta(x_t, t) learns the reverse process. Training loss = MSE between
          the true and predicted noise. Sampling is T (or a strided subset of)
          denoising passes.

Model code lives only in ``src``; the API imports it, the Streamlit UI never does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

IMG_SIZE = 28


# ---------------------------------------------------------------------------
# VAE
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VAEConfig:
    img_size: int = IMG_SIZE
    hidden: Tuple[int, int] = (400, 200)
    latent_dim: int = 4  # chosen by FID over 2 / 4 / 16 (README, Evaluation)


class VAE(nn.Module):
    """MLP encoder -> (mu, logvar) -> reparameterised z -> MLP decoder (Bernoulli means)."""

    def __init__(self, cfg: VAEConfig = VAEConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.img_size * cfg.img_size
        h1, h2 = cfg.hidden
        self.enc = nn.Sequential(nn.Linear(d, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.fc_mu = nn.Linear(h2, cfg.latent_dim)
        self.fc_logvar = nn.Linear(h2, cfg.latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(cfg.latent_dim, h2), nn.ReLU(),
            nn.Linear(h2, h1), nn.ReLU(),
            nn.Linear(h1, d),  # logits; sigmoid gives the Bernoulli mean
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x.flatten(1))
        return self.fc_mu(h), self.fc_logvar(h)

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latent [N, latent_dim] -> image [N, 1, H, W] in [0, 1]."""
        s = self.cfg.img_size
        return torch.sigmoid(self.dec(z)).view(-1, 1, s, s)

    def forward(self, x: torch.Tensor, generator: Optional[torch.Generator] = None):
        mu, logvar = self.encode(x)
        eps = torch.randn(mu.shape, generator=generator, dtype=mu.dtype)
        z = mu + torch.exp(0.5 * logvar) * eps  # reparameterisation trick
        return self.decode_logits(z), mu, logvar


def vae_loss(logits: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor):
    """Per-image (reconstruction BCE, KL). Their sum is the negative ELBO in nats."""
    recon = F.binary_cross_entropy_with_logits(logits, x.flatten(1), reduction="none").sum(1).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()
    return recon, kl


@torch.no_grad()
def vae_sample(model: VAE, n: int, seed: int) -> torch.Tensor:
    """Draw n images from the prior: z ~ N(0, I), x = decoder mean. Returns [n,1,H,W] in [0,1]."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, model.cfg.latent_dim, generator=g)
    return model.decode(z)


@torch.no_grad()
def vae_reconstruct(model: VAE, x01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode to the posterior MEAN and decode it (deterministic). Returns (recon, mu)."""
    mu, _ = model.encode(x01)
    return model.decode(mu), mu


# ---------------------------------------------------------------------------
# DDPM: noise schedule
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DDPMConfig:
    img_size: int = IMG_SIZE
    timesteps: int = 400
    base_channels: int = 16
    time_dim: int = 128
    # Linear schedule of Ho et al. (2020) rescaled from T=1000 to `timesteps`,
    # so the total noise added (and alpha_bar_T ~ 0) stays comparable.
    beta_start_1000: float = 1e-4
    beta_end_1000: float = 0.02


class NoiseSchedule:
    """beta_t, alpha_t = 1 - beta_t and alpha_bar_t = prod_{s<=t} alpha_s for t = 0..T-1."""

    def __init__(self, cfg: DDPMConfig):
        scale = 1000.0 / cfg.timesteps
        self.T = cfg.timesteps
        self.betas = torch.linspace(cfg.beta_start_1000 * scale, cfg.beta_end_1000 * scale,
                                    cfg.timesteps, dtype=torch.float64)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, 0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Forward process in closed form: x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps."""
        ab = self.alpha_bars.to(x0.dtype)[t].view(-1, 1, 1, 1)
        return ab.sqrt() * x0 + (1 - ab).sqrt() * eps

    def respaced(self, steps: int) -> Tuple[List[int], torch.Tensor]:
        """A strided subsequence of `steps` timesteps and the betas that keep it a DDPM.

        Sampling with fewer steps (Nichol & Dhariwal 2021, section 4): keep the
        alpha_bar values at the chosen timesteps and recompute
        beta'_i = 1 - abar_{t_i} / abar_{t_{i-1}}. The reverse step is the same
        ancestral DDPM update, just over a shorter chain.
        """
        steps = max(1, min(steps, self.T))
        ts = sorted({int(round(v)) for v in torch.linspace(0, self.T - 1, steps).tolist()})
        abars = self.alpha_bars[ts]
        prev = torch.cat([torch.ones(1, dtype=abars.dtype), abars[:-1]])
        return ts, 1.0 - abars / prev


# ---------------------------------------------------------------------------
# DDPM: the noise-prediction network (a small U-Net)
# ---------------------------------------------------------------------------
def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of integer timesteps, as in the Transformer positional code."""
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    """GroupNorm-SiLU-conv twice, with the timestep embedding added in between."""

    def __init__(self, c_in: int, c_out: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.time = nn.Linear(time_dim, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(temb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """eps_theta(x_t, t): 28x28 -> 14x14 -> 7x7 and back, with skip connections."""

    def __init__(self, cfg: DDPMConfig = DDPMConfig()):
        super().__init__()
        self.cfg = cfg
        c, td = cfg.base_channels, cfg.time_dim
        self.time_mlp = nn.Sequential(nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        self.inc = nn.Conv2d(1, c, 3, padding=1)
        self.enc1 = ResBlock(c, c, td)                         # 28x28
        self.down1 = nn.Conv2d(c, 2 * c, 4, stride=2, padding=1)  # -> 14x14
        self.enc2 = ResBlock(2 * c, 2 * c, td)
        self.down2 = nn.Conv2d(2 * c, 4 * c, 4, stride=2, padding=1)  # -> 7x7
        self.mid1 = ResBlock(4 * c, 4 * c, td)
        self.mid2 = ResBlock(4 * c, 4 * c, td)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 4, stride=2, padding=1)  # -> 14x14
        self.dec2 = ResBlock(4 * c, 2 * c, td)
        self.up1 = nn.ConvTranspose2d(2 * c, c, 4, stride=2, padding=1)  # -> 28x28
        self.dec1 = ResBlock(2 * c, c, td)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.time_mlp(timestep_embedding(t, self.cfg.time_dim))
        h0 = self.enc1(self.inc(x), temb)
        h1 = self.enc2(self.down1(h0), temb)
        h = self.mid2(self.mid1(self.down2(h1), temb), temb)
        h = self.dec2(torch.cat([self.up2(h), h1], 1), temb)
        h = self.dec1(torch.cat([self.up1(h), h0], 1), temb)
        return self.out(h)


def ddpm_loss(model: UNet, sched: NoiseSchedule, x0: torch.Tensor,
              generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """L_simple = E_{t, eps} || eps - eps_theta(sqrt(abar_t) x0 + sqrt(1-abar_t) eps, t) ||^2."""
    n = x0.shape[0]
    t = torch.randint(0, sched.T, (n,), generator=generator)
    eps = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
    return F.mse_loss(model(sched.q_sample(x0, t, eps), t), eps)


@torch.no_grad()
def ddpm_sample(model: UNet, sched: NoiseSchedule, n: int, seed: int,
                steps: Optional[int] = None, return_trajectory: Sequence[int] = ()):
    """Ancestral sampling of the reverse process, fully determined by `seed`.

    x_T ~ N(0, I); for each kept timestep (high to low)
        x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t / sqrt(1 - abar_t) * eps_theta(x_t, t)) + sigma_t z
    with sigma_t^2 = beta_t (the choice of Ho et al.) and no noise on the last step.
    All randomness comes from one torch.Generator seeded with `seed`, so the same
    (seed, n, steps) gives bit-identical images on the same machine.

    Returns ``(images [n,1,H,W] in [0,1], {step_index: images})`` where the dict
    holds snapshots of x at the requested reverse-step indices (for the UI).
    """
    ts, betas = sched.respaced(steps or sched.T)
    alphas = 1.0 - betas
    abars = torch.cumprod(alphas, 0)
    g = torch.Generator().manual_seed(seed)
    s = model.cfg.img_size
    x = torch.randn(n, 1, s, s, generator=g)
    snaps = {}
    for i in reversed(range(len(ts))):
        t = torch.full((n,), ts[i], dtype=torch.long)
        eps = model(x, t)
        a, ab, b = float(alphas[i]), float(abars[i]), float(betas[i])
        x = (x - b / math.sqrt(1 - ab) * eps) / math.sqrt(a)
        if i > 0:
            x = x + math.sqrt(b) * torch.randn(x.shape, generator=g)
        if (len(ts) - 1 - i) in return_trajectory:
            snaps[len(ts) - 1 - i] = to01(x.clamp(-1, 1))
    return to01(x.clamp(-1, 1)), snaps


def to_pm1(x01: torch.Tensor) -> torch.Tensor:
    """[0, 1] -> [-1, 1]: the DDPM works on zero-centred pixels so N(0, I) is a sensible endpoint."""
    return x01 * 2 - 1


def to01(xpm1: torch.Tensor) -> torch.Tensor:
    return (xpm1 + 1) / 2


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
