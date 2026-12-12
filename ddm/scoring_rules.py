"""Generalized kernel scores used as training losses (Sections 2.2 and 3).

For a model that produces m samples {x_hat_j} of p(x_0 | x_t) and the observed
clean sample x_0, the (negative) generalized kernel score is

    L = 1/m sum_j rho(x_hat_j, x_0)  -  lam / (2 m (m-1)) sum_{j != j'} rho(x_hat_j, x_hat_j')
        `-------- confinement ------'     `-------------------- interaction --------------------'

which is eq. (14) of the paper for a single (x_0, t) pair.

* rho(x, y) = ||x - y||^beta gives the energy score. With beta -> 2 and
  lam = 0 this is the usual MSE denoising loss.
* rho = -k for a characteristic kernel k gives an MMD-style kernel score.

All rho's below are written as functions of the *squared* distance. The kernel
versions are shifted and rescaled so that rho(d^2) ~ d^2 (or ~ d for the exp
kernel) near zero. Adding a constant / multiplying by a positive constant does
not change the minimiser, but it keeps the loss on the same scale as the MSE
loss, which makes learning rates transferable between variants.
"""

import math

import torch


class EnergyRho:
    def __init__(self, beta: float = 1.0, eps: float = 1e-8):
        if not 0.0 < beta <= 2.0:
            raise ValueError(f"beta must be in (0, 2], got {beta}")
        self.beta = beta
        self.eps = eps  # ||x||^beta has an unbounded gradient at 0 when beta < 1

    def __call__(self, sq_dist: torch.Tensor) -> torch.Tensor:
        if self.beta == 2.0:
            return sq_dist
        return (sq_dist + self.eps).pow(self.beta / 2)

    def __repr__(self):
        return f"energy(beta={self.beta})"


class RBFRho:
    """rho = 2 sigma^2 (1 - exp(-d^2 / 2 sigma^2)),  eq. (9b)."""

    def __init__(self, sigma: float):
        self.sigma2 = sigma**2

    def __call__(self, sq_dist):
        return 2 * self.sigma2 * (1 - torch.exp(-sq_dist / (2 * self.sigma2)))

    def __repr__(self):
        return f"rbf(sigma={math.sqrt(self.sigma2):.3g})"


class IMQRho:
    """rho = 2 c^{3/2} (c^{-1/2} - (d^2 + c)^{-1/2}),  eq. (9a)."""

    def __init__(self, c: float):
        self.c = c

    def __call__(self, sq_dist):
        c = self.c
        return 2 * c**1.5 * (c**-0.5 - torch.rsqrt(sq_dist + c))

    def __repr__(self):
        return f"imq(c={self.c})"


class ExpRho:
    """rho = sigma (1 - exp(-d / sigma)),  eq. (9c). Not diffusion compatible."""

    def __init__(self, sigma: float, eps: float = 1e-8):
        self.sigma = sigma
        self.eps = eps

    def __call__(self, sq_dist):
        d = torch.sqrt(sq_dist + self.eps)
        return self.sigma * (1 - torch.exp(-d / self.sigma))

    def __repr__(self):
        return f"exp(sigma={self.sigma})"


def make_rho(name: str, **kw):
    name = name.lower()
    if name == "energy":
        return EnergyRho(beta=kw.get("beta", 1.0))
    if name == "rbf":
        return RBFRho(sigma=kw["sigma"])
    if name == "imq":
        return IMQRho(c=kw["c"])
    if name == "exp":
        return ExpRho(sigma=kw["sigma"])
    raise ValueError(f"unknown kernel '{name}'")


def kernel_score_loss(samples: torch.Tensor, target: torch.Tensor, rho, lam: float):
    """Per-example negative generalized kernel score.

    Args:
        samples: (n, m, ...) model samples, m per conditioning pair.
        target:  (n, ...)    the clean data x_0 each group should match.
        rho:     callable on squared distances.
        lam:     interaction weight lambda in [0, 1].

    Returns:
        (loss, confinement, interaction), each of shape (n,).
    """
    n, m = samples.shape[:2]
    samples = samples.reshape(n, m, -1)
    target = target.reshape(n, 1, -1)

    confinement = rho((samples - target).pow(2).sum(-1)).mean(dim=1)

    if m > 1 and lam > 0:
        # all ordered pairs j != j' inside each group
        diff = samples.unsqueeze(2) - samples.unsqueeze(1)  # (n, m, m, D)
        sq = diff.pow(2).sum(-1)
        off_diag = ~torch.eye(m, dtype=torch.bool, device=samples.device)
        interaction = rho(sq[:, off_diag]).mean(dim=1)
    else:
        interaction = torch.zeros_like(confinement)

    loss = confinement - 0.5 * lam * interaction
    return loss, confinement, interaction


def mmd2(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Unbiased squared MMD with an RBF kernel, used for evaluation in 2D."""
    def k(a, b):
        return torch.exp(-torch.cdist(a, b).pow(2) / (2 * sigma**2))

    n, m = x.shape[0], y.shape[0]
    kxx = k(x, x).fill_diagonal_(0).sum() / (n * (n - 1))
    kyy = k(y, y).fill_diagonal_(0).sum() / (m * (m - 1))
    kxy = k(x, y).mean()
    return kxx + kyy - 2 * kxy
