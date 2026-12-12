"""Evaluate toy runs and reproduce Figures 3 and 4 of the paper.

    python scripts/eval_toy.py --runs diffusion dist_b0.1_l1 dist_b2_l0 --out results
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ddm import mmd2  # noqa: E402
from ddm.toy_data import GaussianMixture2D  # noqa: E402
from train_toy import build_model  # noqa: E402

STEPS = [1, 2, 3, 5, 10, 20, 50, 100]


def load(run_dir: Path):
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu")
    model = build_model(ckpt["config"])
    model.load_state_dict(ckpt["ema"])
    return model.eval()


def label(cfg):
    if cfg["baseline"]:
        return "diffusion (MSE)"
    return f"distributional β={cfg['beta']:g}, λ={cfg['lam']:g}"


@torch.no_grad()
def mmd_vs_steps(model, target, n=4096, seeds=3, churn=1.0):
    out = {}
    for k in STEPS:
        vals = []
        for seed in range(seeds):
            g = torch.Generator().manual_seed(seed)
            x = model.sample((n, 2), num_steps=k, churn=churn, generator=g)
            ref = target.sample(n, generator=torch.Generator().manual_seed(1000 + seed))
            vals.append(mmd2(x, ref).item())
        out[k] = sum(vals) / len(vals)
    return out


@torch.no_grad()
def posterior_std(model, mix, ts, n=4096, draws=8):
    """Average over x_t of the std of x_hat(t, x_t, xi) across xi (Fig. 3 right)."""
    g = torch.Generator().manual_seed(0)
    x0 = mix.sample(n, generator=g)
    result = []
    for t in ts:
        tt = torch.full((n,), float(t))
        xt = model.schedule.add_noise(x0, tt, torch.randn(n, 2, generator=g))
        preds = torch.stack([model.denoise(xt, tt) for _ in range(draws)], 1)
        result.append(preds.std(dim=1).mean().item())
    return result


@torch.no_grad()
def true_posterior_std(mix, ts, n=4096, draws=8):
    g = torch.Generator().manual_seed(0)
    x0 = mix.sample(n, generator=g)
    result = []
    for t in ts:
        xt = (1 - t) * x0 + t * torch.randn(n, 2, generator=g)
        samples = mix.sample_posterior(xt, t, draws, generator=g)
        result.append(samples.std(dim=1).mean().item())
    return result


@torch.no_grad()
def plot_posterior_samples(models, mix, path, ts=(0.99, 0.68, 0.45, 0.23, 0.01), n=2048):
    """Fig. 4: true posterior vs model samples for a single x_t."""
    fig, axes = plt.subplots(2, len(ts), figsize=(3 * len(ts), 6))
    g = torch.Generator().manual_seed(3)
    for row, x0 in enumerate(mix.means):
        for col, t in enumerate(ts):
            ax = axes[row, col]
            xt = (1 - t) * x0 + t * torch.randn(2, generator=g)
            xt_b = xt.expand(n, 2)
            tt = torch.full((n,), t)
            post = mix.sample_posterior(xt[None], t, n, generator=g)[0]
            ax.scatter(*post.T, s=2, alpha=0.3, c="tab:blue", label="true p(x0|xt)")
            for model, color in models:
                pred = model.denoise(xt_b, tt)
                ax.scatter(*pred.T, s=2, alpha=0.3, c=color, label=label(model.cfg_dict))
            ax.scatter(*x0, marker="+", c="orange", s=120, label="x0")
            ax.scatter(*xt, marker="x", c="k", s=60, label="xt")
            ax.set_xlim(-6, 6)
            ax.set_ylim(-3, 8)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"t = {t}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, markerscale=4)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


@torch.no_grad()
def plot_samples_grid(models, target, path, steps=(2, 5, 100), n=2048):
    fig, axes = plt.subplots(len(models), len(steps), figsize=(3.2 * len(steps), 3.2 * len(models)),
                             squeeze=False)
    ref = target.sample(n)
    for i, model in enumerate(models):
        for j, k in enumerate(steps):
            x = model.sample((n, 2), num_steps=k, generator=torch.Generator().manual_seed(0))
            ax = axes[i, j]
            ax.scatter(*ref.T, s=1, c="lightgray")
            ax.scatter(*x.T, s=1, c="tab:green")
            ax.set_xlim(-6, 6)
            ax.set_ylim(-3, 8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{label(model.cfg_dict)}\n{k} steps", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--runs_dir", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--churn", type=float, default=1.0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    mix = GaussianMixture2D()

    models = {}
    for name in args.runs:
        m = load(Path(args.runs_dir) / name)
        m.cfg_dict = json.loads((Path(args.runs_dir) / name / "config.json").read_text())
        models[name] = m

    ts = [i / 20 for i in range(1, 20)]
    metrics = {"mmd2": {}, "posterior_std": {"t": ts, "true": true_posterior_std(mix, ts)}}
    for name, model in models.items():
        print("evaluating", name, flush=True)
        metrics["mmd2"][name] = mmd_vs_steps(model, mix, churn=args.churn)
        if model.is_distributional:
            metrics["posterior_std"][name] = posterior_std(model, mix, ts)
    (out / "toy_metrics.json").write_text(json.dumps(metrics, indent=2))

    # --- Figure 3 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, model in models.items():
        vals = metrics["mmd2"][name]
        ax1.plot(STEPS, [vals[k] for k in STEPS], "o-", label=label(model.cfg_dict))
        if name in metrics["posterior_std"]:
            ax2.plot(ts, metrics["posterior_std"][name], label=label(model.cfg_dict))
    ax2.plot(ts, metrics["posterior_std"]["true"], "k--", label="true posterior")
    ax1.set(xscale="log", yscale="log", xlabel="number of sampling steps",
            ylabel="MMD² (generated vs target)", title="Sample quality vs steps")
    ax2.set(xlabel="t", ylabel="avg std of x̂(t, x_t, ξ) over ξ", title="Posterior spread")
    ax1.legend(fontsize=8)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_mmd_and_posterior_std.png", dpi=130)
    plt.close(fig)

    dist_models = [(m, c) for (n, m), c in zip(
        [(n, m) for n, m in models.items() if m.is_distributional], ["tab:green", "tab:red", "tab:purple"])]
    plot_posterior_samples(dist_models, mix, out / "fig4_posterior_samples.png")
    plot_samples_grid(list(models.values()), mix, out / "samples_vs_steps.png")

    # markdown table for the README
    lines = ["| model | " + " | ".join(f"{k} steps" for k in STEPS) + " |",
             "|---|" + "---|" * len(STEPS)]
    for name, model in models.items():
        vals = metrics["mmd2"][name]
        lines.append(f"| {label(model.cfg_dict)} | " + " | ".join(f"{vals[k]:.4f}" for k in STEPS) + " |")
    (out / "toy_mmd_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
