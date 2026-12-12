"""Train a (distributional) diffusion model on a 2D toy target (Section 6.1).

Examples:
    # distributional model, energy score with beta=0.1, lambda=1
    python scripts/train_toy.py --beta 0.1 --lam 1.0 --population 32 --name dist_b0.1_l1

    # "diffusion-like" energy model (beta=2, lambda=0)
    python scripts/train_toy.py --beta 2.0 --lam 0.0 --population 32 --name dist_b2_l0

    # baseline: ordinary x0-regression diffusion model, no noise input
    python scripts/train_toy.py --baseline --name diffusion
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddm import DistributionalDiffusion, LossConfig, ToyMLP, make_rho, update_ema  # noqa: E402
from ddm.toy_data import get_toy_dataset  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="mixture", choices=["mixture", "checkerboard"])
    p.add_argument("--name", required=True)
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--baseline", action="store_true", help="standard diffusion (MSE, no xi)")
    p.add_argument("--kernel", default="energy", choices=["energy", "rbf", "imq", "exp"])
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--kernel_param", type=float, default=1.0, help="sigma (rbf/exp) or c (imq)")
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--population", type=int, default=32)
    p.add_argument("--weight_bias", type=float, default=0.0, help="b in the sigmoid weighting")
    p.add_argument("--no_weighting", action="store_true", help="use w_t = 1 instead")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--ema", type=float, default=0.99)
    p.add_argument("--dataset_size", type=int, default=102_400)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=1000)
    return p.parse_args()


def build_model(cfg: dict) -> DistributionalDiffusion:
    """Rebuild a model from the config saved next to a checkpoint."""
    net = ToyMLP(distributional=not cfg["baseline"], hidden=cfg["hidden"])
    if cfg["baseline"]:
        rho, loss_cfg = make_rho("energy", beta=2.0), LossConfig(population=1, lam=0.0)
    else:
        rho = make_rho(cfg["kernel"], beta=cfg["beta"], sigma=cfg["kernel_param"], c=cfg["kernel_param"])
        loss_cfg = LossConfig(population=cfg["population"], lam=cfg["lam"])
    loss_cfg.weight_bias = None if cfg["no_weighting"] else cfg["weight_bias"]
    return DistributionalDiffusion(net, rho, loss_cfg)


def lr_at(step, base_lr, warmup):
    if step < warmup:  # cosine warmup
        return base_lr * 0.5 * (1 - math.cos(math.pi * (step + 1) / warmup))
    return base_lr


def main():
    args = parse_args()
    cfg = vars(args)
    torch.manual_seed(args.seed)
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    data = get_toy_dataset(args.dataset).sample(args.dataset_size)
    model = build_model(cfg)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    print(f"[{args.name}] params={sum(p.numel() for p in model.parameters()):,} rho={model.rho} "
          f"m={model.cfg.population} lam={model.cfg.lam}")

    log, t0 = [], time.time()
    running = 0.0
    for step in range(args.steps):
        idx = torch.randint(len(data), (args.batch_size,))
        loss, stats = model.loss(data[idx])

        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, args.warmup)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema(ema, model, args.ema)

        running += loss.item()
        if (step + 1) % args.log_every == 0:
            entry = {"step": step + 1, "loss": running / args.log_every,
                     "confinement": stats["confinement"].item(),
                     "interaction": stats["interaction"].item(),
                     "elapsed_s": round(time.time() - t0, 1)}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            running = 0.0

    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "config": cfg},
               out / "checkpoint.pt")
    (out / "train_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
