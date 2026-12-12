"""Training objective (Algorithm 1) and sampler (Algorithm 2).

The network is always called as ``net(x_t, t, xi, cond)`` and returns a guess of
x_0. For a distributional model ``xi`` is fresh Gaussian noise, so repeated
calls give different samples from (an approximation of) p(x_0 | x_t). A plain
diffusion model just ignores ``xi`` (its ``noise_channels`` is 0).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from .schedule import FlowMatchingSchedule, sigmoid_weight
from .scoring_rules import EnergyRho, kernel_score_loss


@dataclass
class LossConfig:
    population: int = 4         # m, number of xi samples per (x_0, t) pair
    lam: float = 1.0            # lambda, weight of the interaction term
    weight_bias: float | None = None  # b in the sigmoid weighting, None = uniform


class DistributionalDiffusion(nn.Module):
    def __init__(self, net: nn.Module, rho=None, loss_cfg: LossConfig | None = None,
                 schedule: FlowMatchingSchedule | None = None):
        super().__init__()
        self.net = net
        self.rho = rho if rho is not None else EnergyRho(beta=1.0)
        self.cfg = loss_cfg or LossConfig()
        self.schedule = schedule or FlowMatchingSchedule()

        if getattr(net, "noise_channels", 0) == 0 and self.cfg.population > 1:
            raise ValueError("a network without a noise input can't produce a population; "
                             "use population=1 for a standard diffusion model")

    @property
    def is_distributional(self) -> bool:
        return getattr(self.net, "noise_channels", 0) > 0

    def _noise_like(self, x: torch.Tensor) -> torch.Tensor | None:
        if not self.is_distributional:
            return None
        shape = list(x.shape)
        shape[self.net.noise_dim] = self.net.noise_channels
        return torch.randn(shape, device=x.device, dtype=x.dtype)

    def denoise(self, x_t, t, cond=None):
        """One draw of x_hat_theta(t, x_t, xi)."""
        return self.net(x_t, t, self._noise_like(x_t), cond)

    def loss(self, x0: torch.Tensor, cond: torch.Tensor | None = None):
        """Empirical energy / kernel diffusion loss, eq. (14)."""
        n, m = x0.shape[0], self.cfg.population
        t = self.schedule.sample_times(n, device=x0.device)
        x_t = self.schedule.add_noise(x0, t)

        # Each (x_0, x_t, t) pair is repeated m times, then every copy gets
        # its own xi. Equivalent to `replicate_fn` in App. G of the paper.
        rep = lambda v: v.repeat_interleave(m, dim=0) if v is not None else None
        preds = self.denoise(rep(x_t), rep(t), rep(cond))
        preds = preds.reshape(n, m, *x0.shape[1:])

        per_example, conf, inter = kernel_score_loss(preds, x0, self.rho, self.cfg.lam)
        w = sigmoid_weight(self.schedule, t, self.cfg.weight_bias)
        loss = (w * per_example).mean()

        stats = {"loss": loss.detach(), "confinement": conf.mean().detach(),
                 "interaction": inter.mean().detach()}
        return loss, stats

    @torch.no_grad()
    def sample(self, shape, num_steps: int, churn: float = 1.0, cond=None,
               device=None, generator: torch.Generator | None = None,
               return_trajectory: bool = False):
        """Algorithm 2: ancestral sampling on a uniform grid t_0=0 < ... < t_N=1.

        `churn` is epsilon in eq. (4): 0 -> deterministic DDIM, 1 -> DDPM-like.
        """
        device = device or next(self.parameters()).device
        x = torch.randn(shape, device=device, generator=generator)
        ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        traj = [x]

        for k in range(num_steps, 0, -1):
            t, s = ts[k], ts[k - 1]
            t_batch = t.expand(shape[0])
            x0_hat = self.denoise(x, t_batch, cond)
            x = ddim_step(x, x0_hat, s, t, churn, self.schedule, generator)
            if return_trajectory:
                traj.append(x)

        return (x, traj) if return_trajectory else x


def ddim_step(x_t, x0_hat, s, t, churn, schedule, generator=None):
    """Draw x_s ~ N(mu_{s,t}(x0_hat, x_t), Sigma_{s,t}), eq. (4).

    With r_{i,j} = (alpha_t / alpha_s)^i (sigma_s / sigma_t)^j:
        mu    = (e^2 r12 + (1-e^2) r01) x_t + alpha_s (1 - e^2 r22 - (1-e^2) r11) x0
        Sigma = sigma_s^2 (1 - (e^2 r11 + 1 - e^2)^2)
    """
    a_s, a_t = schedule.alpha(s), schedule.alpha(t)
    s_s, s_t = schedule.sigma(s), schedule.sigma(t)
    e2 = churn**2

    def r(i, j):
        return (a_t / a_s) ** i * (s_s / s_t) ** j

    c_xt = e2 * r(1, 2) + (1 - e2) * r(0, 1)
    c_x0 = a_s * (1 - e2 * r(2, 2) - (1 - e2) * r(1, 1))
    var = s_s**2 * (1 - (e2 * r(1, 1) + 1 - e2) ** 2)

    mean = c_xt * x_t + c_x0 * x0_hat
    if float(var) <= 0:  # last step (s = 0) or churn = 0
        return mean
    noise = torch.randn(x_t.shape, device=x_t.device, generator=generator)
    return mean + var.clamp(min=0).sqrt() * noise


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p, 1 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)

