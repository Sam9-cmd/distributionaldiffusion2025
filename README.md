# Distributional Diffusion Models with Scoring Rules (PyTorch)

A from-scratch PyTorch implementation of
*Distributional Diffusion Models with Scoring Rules*
(De Bortoli, Galashov, et al., ICML 2025).

## The idea in one paragraph

A standard diffusion model trains a denoiser with MSE, so it learns only the
conditional **mean** E[x₀ | xₜ]. That is fine when you take many small sampling
steps, but with only a handful of steps, replacing p(x₀ | xₜ) by a point mass at
its mean gives blurry, over-concentrated samples. The paper keeps the forward
process and the DDIM sampler, but feeds extra Gaussian noise ξ to the network
so that x̂θ(t, xₜ, ξ) becomes a **sample** from p(x₀ | xₜ). The network is trained
with a proper scoring rule (generalized energy score) instead of MSE:

```
L = E_t w_t [ 1/m Σ_j ‖x₀ − x̂_j‖^β  −  λ/(2m(m−1)) Σ_{j≠j'} ‖x̂_j − x̂_j'‖^β ]
             └─── confinement ───┘      └────────── interaction ──────────┘
```

β → 2, λ = 0 recovers the usual diffusion loss; β ∈ (0, 2), λ = 1 is a strictly
proper score that learns the full posterior. Kernel scores (RBF, IMQ, exp) are
also supported.

## What's in the repo

```
ddm/
  schedule.py       flow-matching schedule α_t = 1−t, σ_t = t; sigmoid loss weighting
  scoring_rules.py  energy / RBF / IMQ / exp scores, the population loss (eq. 14), MMD
  diffusion.py      DistributionalDiffusion: Algorithm 1 (loss) + Algorithm 2 (sampler with churn ε)
  networks.py       2D MLP (App. I.1) and a conditional U-Net with adaptive RMSNorm (App. I.2)
  toy_data.py       2-Gaussian mixture with closed-form posterior, checkerboard
scripts/
  train_toy.py      2D experiments
  eval_toy.py       reproduces Fig. 3 (MMD vs. steps, posterior std) and Fig. 4
  train_images.py   class-conditional CIFAR-10
tests/              unit tests for the math (see below)
```

A few implementation notes:

* **Population trick.** Each (x₀, xₜ, t) is repeated m times with independent ξ,
  and the interaction term is computed over all m(m−1) ordered pairs in one
  batched op (same as `replicate_fn` in App. G).
* **One sampler for both models.** `ddim_step` implements eq. (4) for any churn
  ε ∈ [0, 1] (ε = 0 → DDIM, ε = 1 → DDPM ancestral). A plain diffusion model is
  just a network with `noise_channels = 0`, `m = 1`, `β = 2`, `λ = 0`.
* **Kernel scaling.** Kernel ρ's are shifted/rescaled so ρ(d²) ≈ d² near 0 —
  this doesn't change the optimum but keeps the loss on the MSE scale, so the
  same learning rate works across variants.
* **β < 1** has an infinite gradient at distance 0, so a tiny ε is added inside the norm.

## Tests

```bash
python -m pytest -q tests
```

The tests check things that are easy to get subtly wrong:

* β = 2, λ = 0 gives exactly the MSE loss.
* The vectorized interaction term matches a naive double loop.
* **Proposition 4.1**: fitting a Gaussian with the generalized energy score
  recovers the predicted variance shrinkage (2λ^{−2/(2−β)} − 1)^{−1}.
* `ddim_step` with ε = 1 gives the exact Gaussian posterior q(x_s | x_t, x₀), and the
  last step returns x̂₀.
* The closed-form mixture posterior matches brute-force Bayes on a grid.
* End-to-end shape/gradient checks for both networks.

## 2D results

Target: 0.5 N((3,3), 0.25 I) + 0.5 N((−3,3), 0.25 I). All models use the same MLP
and were trained for 30k steps (the paper uses 100k), batch 128, population m = 32,
Adam 1e-3, EMA 0.99, sigmoid weighting with b = 0. Sampling uses ε = 1.
Numbers are squared MMD (RBF, σ = 1) between 4096 generated and 4096 target samples,
averaged over 3 seeds (lower is better).

| model | 1 steps | 2 steps | 3 steps | 5 steps | 10 steps | 20 steps | 50 steps | 100 steps |
|---|---|---|---|---|---|---|---|---|
| diffusion (MSE) | 0.9122 | 0.1092 | 0.0474 | 0.0168 | 0.0061 | 0.0022 | 0.0010 | 0.0010 |
| distributional β=0.1, λ=1 | 0.0114 | 0.0006 | 0.0002 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0003 |
| distributional β=0.1, λ=0.5 | 0.0128 | 0.0089 | 0.0060 | 0.0041 | 0.0023 | 0.0010 | 0.0012 | 0.0008 |
| distributional β=2, λ=0 | 0.8607 | 0.1019 | 0.0482 | 0.0179 | 0.0058 | 0.0022 | 0.0011 | 0.0009 |

![fig3](results/fig3_mmd_and_posterior_std.png)

**What this shows**

* With **2 steps**, the distributional model (β = 0.1, λ = 1) gets **~190× lower MMD²**
  than the standard diffusion model (0.0006 vs 0.109). At 5 steps it is ~120× lower.
  The standard model only catches up at 50–100 steps.
* The β = 2, λ = 0 model behaves exactly like standard diffusion, as the theory says
  it should: it collapses to the posterior mean (std ≈ 0 in the right panel).
* With λ = 0.5 the learned posterior std is about 0.55× the true one. Proposition 4.1
  predicts (2·λ^(−2/(2−β)) − 1)^(−1/2) ≈ 0.56×.

Left: sample quality vs. number of steps. Right: spread of x̂θ(t, xₜ, ξ) over ξ,
compared with the spread of the true posterior p(x₀ | xₜ) (dashed).

![fig4](results/fig4_posterior_samples.png)

Samples of x̂θ(t, xₜ, ·) for a single xₜ (green/red) against the exact posterior
(blue). Top row: x₀ = (3, 3); bottom: x₀ = (−3, 3).

![samples](results/samples_vs_steps.png)

### Reproduce

```bash
pip install -r requirements.txt
python scripts/train_toy.py --baseline --name diffusion --steps 30000
python scripts/train_toy.py --beta 0.1 --lam 1.0 --name dist_b0.1_l1 --steps 30000
python scripts/train_toy.py --beta 0.1 --lam 0.5 --name dist_b0.1_l0.5 --steps 30000
python scripts/train_toy.py --beta 2.0 --lam 0.0 --name dist_b2_l0 --steps 30000
python scripts/eval_toy.py --runs diffusion dist_b0.1_l1 dist_b0.1_l0.5 dist_b2_l0
```

Each run takes ~25 min on a single CPU core.

## Images (CIFAR-10)

```bash
python scripts/train_images.py --name cifar_dist --beta 1.0 --lam 1.0 --population 4
python scripts/train_images.py --name cifar_diff --baseline
```

This follows App. I.2 (U-Net with channel mults (1, 2, 2, 2), 2 res blocks per level,
attention at 16×16 and in the bottleneck, adaptive RMSNorm conditioning, ξ concatenated
on channels, m = 4). It needs a GPU — the paper trains for 1M steps. I've only run it
as a smoke test (`--fake_data`), so I don't report FID numbers here.

## Differences from the paper

* Smaller time embedding in the 2D MLP (128/256 instead of 2048) so it trains fast on CPU.
* 30k instead of 100k training steps for the 2D experiments.
* The image baseline predicts x₀ rather than velocity.
* No robotics (LIBERO) experiments.

## Citation

```bibtex
@inproceedings{debortoli2025distributional,
  title     = {Distributional Diffusion Models with Scoring Rules},
  author    = {De Bortoli, Valentin and Galashov, Alexandre and Guntupalli, J. Swaroop and
               Zhou, Guangyao and Murphy, Kevin and Gretton, Arthur and Doucet, Arnaud},
  booktitle = {International Conference on Machine Learning},
  year      = {2025}
}
```
