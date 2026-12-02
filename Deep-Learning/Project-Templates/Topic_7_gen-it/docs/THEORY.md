# Theory: the ELBO, the VAE loss, and the DDPM loss

GenStudio trains two models of the same distribution $p(x)$ over 28×28 images. This
document derives both training objectives from one starting point, the variational
principle, and maps every step to the line of code that implements it
([`src/models.py`](../src/models.py)).

---

## 1. The problem: maximise $\log p_\theta(x)$ when it cannot be computed

A latent-variable model writes the data distribution as a marginal:

$$p_\theta(x) = \int p_\theta(x \mid z)\, p(z)\, dz .$$

Maximum likelihood wants $\sum_i \log p_\theta(x_i)$, but for a neural decoder the
integral over $z$ has no closed form and Monte-Carlo estimates of it from the prior
are hopeless (almost every $z \sim p(z)$ explains a given $x$ badly). The posterior
$p_\theta(z \mid x) = p_\theta(x \mid z)p(z)/p_\theta(x)$ is just as intractable,
because it contains the same integral.

## 2. The variational principle and the ELBO

Introduce any distribution $q_\phi(z \mid x)$ (the *encoder*) and rewrite the
log-evidence exactly:

$$
\begin{aligned}
\log p_\theta(x)
&= \mathbb{E}_{q_\phi(z|x)}\big[\log p_\theta(x)\big] \\
&= \mathbb{E}_{q_\phi(z|x)}\Big[\log \frac{p_\theta(x, z)}{p_\theta(z \mid x)}\Big] \\
&= \mathbb{E}_{q_\phi(z|x)}\Big[\log \frac{p_\theta(x, z)}{q_\phi(z \mid x)}\Big]
 + \mathbb{E}_{q_\phi(z|x)}\Big[\log \frac{q_\phi(z \mid x)}{p_\theta(z \mid x)}\Big] \\
&= \underbrace{\mathbb{E}_{q_\phi(z|x)}\big[\log p_\theta(x,z) - \log q_\phi(z\mid x)\big]}_{\text{ELBO}(\theta,\phi;\,x)}
 \;+\; \underbrace{\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big)}_{\ge 0}.
\end{aligned}
$$

Because a KL divergence is never negative, $\log p_\theta(x) \ge \text{ELBO}$: the
**evidence lower bound**. Two consequences drive everything that follows:

1. Maximising the ELBO over $\theta$ pushes up a lower bound on the likelihood.
2. Maximising it over $\phi$ (with $\theta$ fixed) cannot change $\log p_\theta(x)$, so it
   must *shrink the gap* $\mathrm{KL}(q_\phi \,\|\, p_\theta(z|x))$: the encoder is trained
   to approximate the true posterior. This is the variational principle: replace an
   intractable posterior by the best member of a tractable family.

(The same bound follows from Jensen's inequality,
$\log \mathbb{E}_q[p(x,z)/q] \ge \mathbb{E}_q[\log p(x,z)/q]$, but the identity above
also tells us what the gap is.)

## 3. From the ELBO to the VAE loss

Split $\log p_\theta(x,z) = \log p_\theta(x\mid z) + \log p(z)$:

$$
\text{ELBO} = \underbrace{\mathbb{E}_{q_\phi(z|x)}\big[\log p_\theta(x \mid z)\big]}_{\text{reconstruction}}
\;-\; \underbrace{\mathrm{KL}\big(q_\phi(z \mid x)\,\|\,p(z)\big)}_{\text{regulariser}} .
$$

**Reconstruction term.** The decoder outputs Bernoulli means $\hat{x} = \sigma(f_\theta(z))$
for each pixel (our pixels are in $[0,1]$, mostly near 0 or 1). Then
$\log p_\theta(x\mid z) = \sum_j x_j \log \hat x_j + (1-x_j)\log(1-\hat x_j)$, the
negative binary cross-entropy. Code: `F.binary_cross_entropy_with_logits(...).sum(1)` in
`vae_loss`, summed over the 784 pixels so both terms are in nats per image.

**Why the KL term is there: a latent regulariser.** Without it, the encoder could give
every image its own tiny, far-apart region of latent space, reconstruction would be
perfect, and the decoder would never have seen what lies *between* those regions, so
sampling $z \sim \mathcal{N}(0,I)$ would decode garbage. The KL term charges the
encoder, in nats, for every bit of information about $x$ that it stores in $z$ beyond
what the prior already says. It pulls all posteriors toward one shared, smooth,
unit-Gaussian region, which is exactly the region we sample from at generation time. It
is also the term the ELBO identity *requires*: it comes from $\log p(z) - \log q(z\mid x)$,
not from a heuristic.

**Closed form.** With $q_\phi(z\mid x) = \mathcal{N}(\mu, \mathrm{diag}\,\sigma^2)$ and
$p(z) = \mathcal{N}(0, I)$ over $d$ dimensions ($d = 4$ for the deployed VAE),

$$\mathrm{KL} = -\tfrac12 \sum_{k=1}^{d}\big(1 + \log \sigma_k^2 - \mu_k^2 - \sigma_k^2\big).$$

Code: `-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)`.

**The reparameterisation trick.** The expectation over $q_\phi$ depends on $\phi$, so we
cannot backpropagate through a sample drawn from it. Writing
$z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$
moves the randomness into $\epsilon$, which does not depend on $\phi$; the gradient of a
one-sample estimate is then unbiased. Code: `z = mu + torch.exp(0.5 * logvar) * eps` in
`VAE.forward`.

**Loss we minimise:** $\mathcal{L}_\text{VAE} = \text{BCE} + \text{KL} = -\text{ELBO}$
(`recon + kl` in `scripts/train.py`). The held-out ELBO is reported for every run.

## 4. DDPM: a VAE whose encoder is fixed and whose latents have the data's shape

A denoising diffusion probabilistic model (Ho et al., 2020) uses a chain of latents
$x_1, \dots, x_T$, each the same size as the image $x_0$.

### 4.1 The forward process (the "encoder", fixed, with no parameters)

$$q(x_t \mid x_{t-1}) = \mathcal{N}\big(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big),\qquad t = 1..T,$$

with a small variance schedule $\beta_t$. GenStudio uses $T = 400$ and the linear
schedule of Ho et al. rescaled from $T=1000$
($\beta_t$ from $2.5\times10^{-4}$ to $0.05$; `NoiseSchedule`). Each step shrinks the signal
slightly and adds a little Gaussian noise.

**Closed form for any $t$.** Let $\alpha_t = 1-\beta_t$ and $\bar\alpha_t = \prod_{s\le t}\alpha_s$.
Composing Gaussians (the sum of independent Gaussians is Gaussian, and the variances add):

$$q(x_t \mid x_0) = \mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t) I\big)
\quad\Longleftrightarrow\quad
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ \ \epsilon\sim\mathcal N(0,I).$$

Proof sketch by induction: if $x_{t-1} = \sqrt{\bar\alpha_{t-1}}x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\epsilon'$,
then $x_t = \sqrt{\alpha_t}x_{t-1} + \sqrt{\beta_t}\,\epsilon''$ has mean $\sqrt{\bar\alpha_t}x_0$ and
noise variance $\alpha_t(1-\bar\alpha_{t-1}) + \beta_t = 1 - \bar\alpha_t$. This is what makes
training cheap: we can jump to any $t$ in one step (`NoiseSchedule.q_sample`). Our schedule
gives $\bar\alpha_T \approx 3.6\times10^{-5}$, so $x_T$ is indistinguishable from $\mathcal{N}(0,I)$.
(Images are mapped to $[-1, 1]$ first, so pure noise is a sensible endpoint.)

### 4.2 The reverse process (the "decoder", learned)

$$p_\theta(x_{0:T}) = p(x_T)\prod_{t=1}^{T} p_\theta(x_{t-1}\mid x_t),\qquad
p(x_T) = \mathcal{N}(0,I),\qquad
p_\theta(x_{t-1}\mid x_t) = \mathcal{N}\big(\mu_\theta(x_t,t),\ \sigma_t^2 I\big).$$

When $\beta_t$ is small the true reverse step is close to Gaussian, which is why a
Gaussian reverse model can work at all.

### 4.3 The ELBO, again

Treat $x_{1:T}$ as the latent $z$ and $q(x_{1:T}\mid x_0)$ as the encoder in section 2:

$$\log p_\theta(x_0) \ge \mathbb{E}_q\Big[\log \frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\Big].$$

Using Bayes on the forward chain, $q(x_t\mid x_{t-1}) = q(x_t\mid x_{t-1}, x_0) =
q(x_{t-1}\mid x_t,x_0)\,q(x_t\mid x_0)/q(x_{t-1}\mid x_0)$, the product telescopes and the
negative ELBO splits into a sum of KL terms:

$$
-\text{ELBO} =
\underbrace{\mathrm{KL}\big(q(x_T\mid x_0)\,\|\,p(x_T)\big)}_{L_T\ \text{(no parameters)}}
+ \sum_{t=2}^{T}\underbrace{\mathbb{E}_q\,\mathrm{KL}\big(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\big)}_{L_{t-1}}
\;\underbrace{-\ \mathbb{E}_q \log p_\theta(x_0\mid x_1)}_{L_0}.
$$

Compare with the VAE: $L_0$ is a reconstruction term, the rest are KL terms. A DDPM is
a hierarchical VAE whose encoder is fixed noise and whose KL terms compare the model's
denoising step with the *true* denoising step.

### 4.4 The true denoising step is Gaussian and known

Conditioned on $x_0$, the forward process can be inverted exactly (Bayes on three
Gaussians):

$$q(x_{t-1}\mid x_t, x_0) = \mathcal{N}\big(\tilde\mu_t(x_t,x_0),\ \tilde\beta_t I\big),\quad
\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t,\quad
\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t .$$

Substituting $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ from 4.1:

$$\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\Big).$$

### 4.5 From KL terms to "predict the noise"

Both distributions in $L_{t-1}$ are Gaussians with the same fixed variance $\sigma_t^2$,
and the KL between two such Gaussians is a squared distance between their means:

$$L_{t-1} = \mathbb{E}_q\Big[\frac{1}{2\sigma_t^2}\big\|\tilde\mu_t(x_t,x_0) - \mu_\theta(x_t,t)\big\|^2\Big] + C .$$

Section 4.4 says what the target mean looks like, so parameterise the model the same way,
with a network that predicts the noise:

$$\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big).$$

The $x_t$ terms cancel and

$$L_{t-1} = \mathbb{E}_{x_0,\epsilon}\Big[\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\,
\big\|\epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\|^2\Big].$$

**The simple loss.** Ho et al. drop the $t$-dependent weight and sample $t$ uniformly:

$$L_\text{simple}(\theta) = \mathbb{E}_{t\sim\mathcal U\{1..T\},\ x_0,\ \epsilon\sim\mathcal N(0,I)}
\Big\|\epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\Big\|^2 .$$

Code: `ddpm_loss` draws `t`, draws `eps`, forms `q_sample(x0, t, eps)`, and returns
`F.mse_loss(model(x_t, t), eps)`.

**Intuition.** Take a clean image, bury it under a random amount of noise you chose
yourself, and ask the network which noise you added. Because you made the noise, the
right answer is known exactly; it is plain supervised regression. A network that can
always say "this part is noise" can be run backwards from pure noise: each step removes
a little of what it believes is noise. Dropping the weights makes the loss *not* the
exact ELBO; it down-weights the small-$t$ terms (fine detail the eye barely notices) and
up-weights the large-$t$ terms (global structure), which Ho et al. found gives better
samples. It also has a second reading: $\epsilon_\theta(x_t, t)/\sqrt{1-\bar\alpha_t}$
estimates the negative score $-\nabla_{x_t}\log q(x_t)$, so the DDPM is learning which
direction makes a noisy image more probable.

### 4.6 Sampling, and sampling with fewer steps

Ancestral sampling of the learned reverse chain (Ho et al., Algorithm 2):
$x_T \sim \mathcal{N}(0,I)$, then for $t = T..1$

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big) + \sigma_t z,\quad z\sim\mathcal N(0,I),$$

with $\sigma_t^2 = \beta_t$ and $z = 0$ on the last step (`ddpm_sample`). Render's free
instance has a fraction of one CPU, so the API samples over a strided subsequence of
$S \le T$ timesteps $\tau_1 < \dots < \tau_S$, keeping $\bar\alpha_{\tau_i}$ and recomputing
$\beta'_i = 1 - \bar\alpha_{\tau_i}/\bar\alpha_{\tau_{i-1}}$ (Nichol & Dhariwal, 2021,
§4). That is still a DDPM, just with a coarser chain, and the same network serves it
because $\epsilon_\theta$ was trained at every $t$ (`NoiseSchedule.respaced`). The
Evaluation tab shows the cost of fewer steps.

All randomness in sampling (the starting noise and every $z$) comes from one
`torch.Generator` seeded with the request's seed. The output is therefore a pure function
of (checkpoint, seed, batch size, steps). That is what the determinism test checks and
what lets the audit view re-generate a sample from its manifest.

## 5. The two models side by side

| | VAE | DDPM |
|---|---|---|
| Latent | $z \in \mathbb{R}^{4}$ (2 and 16 in the ablation) | $x_1..x_T \in \mathbb{R}^{784}$ each |
| Encoder | learned, $q_\phi(z\mid x)$ | fixed noise, $q(x_t \mid x_{t-1})$ |
| Objective | exact $-$ELBO (BCE + KL) | re-weighted ELBO ($L_\text{simple}$) |
| What the KL does | keeps $q(z\mid x)$ near the prior so prior samples decode | compares learned and true denoising steps; becomes the MSE |
| Sampling cost | 1 decoder pass | $S$ U-Net passes ($S$ = 10..400) |
| Typical failure | blurry samples: a Gaussian/Bernoulli decoder averages over what the 4-d code cannot hold; prior samples land in "holes" between the clusters of codes | slow; with few steps or little training, noisy or malformed strokes |
| Has an encoder to a compact code | yes (Reconstruct tab) | no |

## References

- Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*.
- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. *NeurIPS*.
- Nichol, A., & Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. *ICML*.
- Heusel, M., et al. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium (FID). *NeurIPS*.
- Salimans, T., et al. (2016). Improved techniques for training GANs (Inception Score). *NeurIPS*.
