"""Noise schedule and loss weighting.

We use the flow-matching / rectified-flow interpolation from the paper (eq. 3):

    x_t = alpha_t * x_0 + sigma_t * z,   alpha_t = 1 - t,   sigma_t = t,

so t=0 is clean data and t=1 is pure Gaussian noise.
"""

import torch


class FlowMatchingSchedule:
    def __init__(self, t_min: float = 1e-2, t_max: float = 1.0 - 1e-2):
        # t_min / t_max are the "safety epsilon" from App. I.1. They keep the
        # log-SNR finite when we sample training times.
        self.t_min = t_min
        self.t_max = t_max

    @staticmethod
    def alpha(t: torch.Tensor) -> torch.Tensor:
        return 1.0 - t

    @staticmethod
    def sigma(t: torch.Tensor) -> torch.Tensor:
        return t

    def log_snr(self, t: torch.Tensor) -> torch.Tensor:
        a, s = self.alpha(t), self.sigma(t)
        return 2.0 * (torch.log(a) - torch.log(s))

    def sample_times(self, n: int, device=None) -> torch.Tensor:
        u = torch.rand(n, device=device)
        return self.t_min + (self.t_max - self.t_min) * u

    def add_noise(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        if noise is None:
            noise = torch.randn_like(x0)
        a = _expand_like(self.alpha(t), x0)
        s = _expand_like(self.sigma(t), x0)
        return a * x0 + s * noise


def sigmoid_weight(schedule: FlowMatchingSchedule, t: torch.Tensor, bias: float | None) -> torch.Tensor:
    """w_t = sigmoid(log(alpha_t^2 / sigma_t^2) - b)   (Kingma & Gao, 2023).

    Passing bias=None turns weighting off (w_t = 1).
    """
    if bias is None:
        return torch.ones_like(t)
    return torch.sigmoid(schedule.log_snr(t) - bias)


def _expand_like(v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape a (batch,) tensor so it broadcasts against x of shape (batch, ...)."""
    return v.reshape(v.shape[0], *([1] * (x.dim() - 1)))
