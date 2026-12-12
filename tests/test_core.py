import math

import pytest
import torch

from ddm import (DistributionalDiffusion, EnergyRho, FlowMatchingSchedule, IMQRho, LossConfig,
                 RBFRho, ToyMLP, UNet, ddim_step, kernel_score_loss)
from ddm.toy_data import GaussianMixture2D


def test_beta2_lambda0_is_mse():
    x0 = torch.randn(8, 3)
    preds = torch.randn(8, 5, 3)
    loss, _, _ = kernel_score_loss(preds, x0, EnergyRho(beta=2.0), lam=0.0)
    expected = (preds - x0[:, None]).pow(2).sum(-1).mean(1)
    torch.testing.assert_close(loss, expected)


def test_interaction_matches_naive_loop():
    torch.manual_seed(0)
    preds, x0 = torch.randn(3, 4, 2), torch.randn(3, 2)
    rho = EnergyRho(beta=1.0, eps=0.0)
    _, _, inter = kernel_score_loss(preds, x0, rho, lam=1.0)
    for i in range(3):
        pairs = [torch.dist(preds[i, j], preds[i, k]) for j in range(4) for k in range(4) if j != k]
        assert math.isclose(inter[i].item(), torch.stack(pairs).mean().item(), rel_tol=1e-5)


@pytest.mark.parametrize("rho", [RBFRho(sigma=3.0), IMQRho(c=2.0)])
def test_kernels_behave_like_squared_distance_near_zero(rho):
    d2 = torch.tensor([1e-4, 1e-3])
    torch.testing.assert_close(rho(d2), d2, rtol=1e-2, atol=1e-8)


def test_gaussian_variance_shrinks_with_lambda():
    """Prop. 4.1: fitting N(mu, s^2) with the generalized energy score gives
    variance (2 * lam^{-2/(2-beta)} - 1)^-1 * true variance."""
    torch.manual_seed(0)
    beta, lam = 1.0, 0.5
    target = torch.randn(4096, 1)
    log_s = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([log_s], lr=0.05)
    for _ in range(400):
        samples = log_s.exp() * torch.randn(4096, 16, 1)
        loss, _, _ = kernel_score_loss(samples, target, EnergyRho(beta), lam)
        opt.zero_grad()
        loss.mean().backward()
        opt.step()
    predicted = (2 * lam ** (-2 / (2 - beta)) - 1) ** -1
    assert abs(log_s.exp().item() ** 2 - predicted) < 0.05


def test_ddim_step_ddpm_posterior():
    """churn=1 must give the exact Gaussian posterior q(x_s | x_t, x_0)."""
    sch = FlowMatchingSchedule()
    s, t = torch.tensor(0.3), torch.tensor(0.7)
    x0, xt = torch.tensor([[1.0]]), torch.tensor([[0.2]])
    gen = torch.Generator().manual_seed(0)
    draws = torch.cat([ddim_step(xt.expand(20000, 1), x0.expand(20000, 1), s, t, 1.0, sch, gen)])

    a_s, a_t, s_s, s_t = 1 - s, 1 - t, s, t
    a_ts = a_t / a_s
    var_ts = s_t**2 - a_ts**2 * s_s**2
    mean = (a_ts * s_s**2 / s_t**2) * xt + (a_s * var_ts / s_t**2) * x0
    var = var_ts * s_s**2 / s_t**2
    assert abs(draws.mean() - mean.item()) < 0.01
    assert abs(draws.var() - var.item()) < 0.01


def test_ddim_step_deterministic_and_final():
    sch = FlowMatchingSchedule()
    x0, xt = torch.randn(4, 2), torch.randn(4, 2)
    out = ddim_step(xt, x0, torch.tensor(0.0), torch.tensor(0.1), 1.0, sch)
    torch.testing.assert_close(out, x0)  # the step to t=0 returns x0_hat
    a = ddim_step(xt, x0, torch.tensor(0.4), torch.tensor(0.5), 0.0, sch)
    b = ddim_step(xt, x0, torch.tensor(0.4), torch.tensor(0.5), 0.0, sch)
    torch.testing.assert_close(a, b)


def test_mixture_posterior_matches_bayes_numerically():
    mix = GaussianMixture2D()
    x_t, t = torch.tensor([[0.5, 1.0]]), 0.6
    w, nu, std = mix.posterior(x_t, t)
    # brute-force on a grid
    g = torch.linspace(-6, 6, 601)
    xx, yy = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([xx.flatten(), yy.flatten()], -1)
    log_prior = torch.logsumexp(torch.stack(
        [-((grid - m) ** 2).sum(-1) / (2 * mix.std**2) for m in mix.means]), 0)
    log_lik = -((x_t - (1 - t) * grid) ** 2).sum(-1) / (2 * t**2)
    p = torch.softmax(log_prior + log_lik, 0)
    torch.testing.assert_close((p[:, None] * grid).sum(0), (w[0, :, None] * nu[0]).sum(0),
                               atol=1e-3, rtol=1e-3)


def test_end_to_end_shapes():
    net = ToyMLP(distributional=True, hidden=16, time_emb_dim=16, time_hidden=16)
    model = DistributionalDiffusion(net, EnergyRho(0.5), LossConfig(population=4, lam=1.0, weight_bias=0.0))
    loss, stats = model.loss(torch.randn(10, 2))
    loss.backward()
    assert model.sample((7, 2), num_steps=3).shape == (7, 2)

    unet = UNet(base=16, mults=(1, 2), image_size=8, attn_resolutions=(4,), num_classes=10)
    model = DistributionalDiffusion(unet, EnergyRho(1.0), LossConfig(population=2))
    y = torch.randint(10, (3,))
    loss, _ = model.loss(torch.randn(3, 3, 8, 8), cond=y)
    loss.backward()
    assert model.sample((3, 3, 8, 8), num_steps=2, cond=y).shape == (3, 3, 8, 8)


def test_plain_diffusion_rejects_population():
    with pytest.raises(ValueError):
        DistributionalDiffusion(ToyMLP(distributional=False), loss_cfg=LossConfig(population=4))
