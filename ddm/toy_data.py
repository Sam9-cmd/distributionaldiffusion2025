"""2D targets used in Section 6.1 / App. K.1, plus the exact posterior for the
Gaussian mixture so we can compare learned and true p(x_0 | x_t)."""

import torch

from .schedule import FlowMatchingSchedule


class GaussianMixture2D:
    """p_0 = 0.5 N(mu_1, s^2 I) + 0.5 N(mu_2, s^2 I), mu = (3, 3) and (-3, 3)."""

    def __init__(self, means=((3.0, 3.0), (-3.0, 3.0)), std=0.5):
        self.means = torch.tensor(means)
        self.std = std

    def sample(self, n, generator=None):
        idx = torch.randint(len(self.means), (n,), generator=generator)
        return self.means[idx] + self.std * torch.randn(n, 2, generator=generator)

    def posterior(self, x_t: torch.Tensor, t: float, schedule=FlowMatchingSchedule()):
        """Returns (weights (n, K), means (n, K, 2), std) of p(x_0 | x_t).

        Each component is Gaussian, so the posterior is again a mixture with
            Sigma = (a^2/s_t^2 + 1/s^2)^-1,  nu_k = Sigma (a/s_t^2 x_t + mu_k/s^2),
            w_k  ∝ N(x_t; a mu_k, (a^2 s^2 + s_t^2) I).
        """
        t = torch.as_tensor(t, dtype=x_t.dtype)
        a, st = schedule.alpha(t), schedule.sigma(t)
        var0 = self.std**2
        post_var = 1.0 / (a**2 / st**2 + 1.0 / var0)

        mu = self.means.to(x_t)  # (K, 2)
        nu = post_var * (a / st**2 * x_t[:, None, :] + mu[None] / var0)

        marg_var = a**2 * var0 + st**2
        logits = -((x_t[:, None, :] - a * mu[None]) ** 2).sum(-1) / (2 * marg_var)
        weights = torch.softmax(logits, dim=-1)
        return weights, nu, post_var.sqrt()

    def sample_posterior(self, x_t, t, num_samples, generator=None):
        w, nu, std = self.posterior(x_t, t)
        n = x_t.shape[0]
        comp = torch.multinomial(w, num_samples, replacement=True, generator=generator)  # (n, S)
        centers = torch.gather(nu, 1, comp[..., None].expand(-1, -1, 2))
        return centers + std * torch.randn(n, num_samples, 2, generator=generator)


class Checkerboard2D:
    """4x4 checkerboard on [-4, 4]^2 (as in Galashov et al., 2025)."""

    def sample(self, n, generator=None):
        x1 = torch.rand(n, generator=generator) * 8 - 4
        col_parity = torch.floor(x1 / 2) % 2
        # pick one of the two "on" cells in this column, cells are 2x2
        row = 2 * torch.randint(2, (n,), generator=generator) + col_parity
        x2 = -4 + 2 * row + 2 * torch.rand(n, generator=generator)
        return torch.stack([x1, x2], dim=1)


def get_toy_dataset(name: str):
    if name == "mixture":
        return GaussianMixture2D()
    if name == "checkerboard":
        return Checkerboard2D()
    raise ValueError(name)
