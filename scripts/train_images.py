"""Class-conditional CIFAR-10 (Section 6.2). Needs a GPU for real runs.

    # distributional model (paper: m=4, best beta/lambda depend on #steps)
    python scripts/train_images.py --name cifar_dist --beta 1.0 --lam 1.0 --population 4

    # standard diffusion baseline
    python scripts/train_images.py --name cifar_diff --baseline

    # smoke test on random data, CPU friendly
    python scripts/train_images.py --name smoke --fake_data --steps 20 --base 32 --batch_size 4
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddm import DistributionalDiffusion, LossConfig, UNet, make_rho, update_ema  # noqa: E402


def get_loader(args):
    import torchvision
    import torchvision.transforms as T

    tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    if args.fake_data:
        ds = torchvision.datasets.FakeData(512, (3, 32, 32), 10, transform=tf)
    else:
        ds = torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True, transform=tf)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                      num_workers=args.workers, pin_memory=torch.cuda.is_available())


def infinite(loader):
    while True:
        yield from loader


def save_grid(model, path, steps, device, n_per_class=8):
    import torchvision.utils as vutils
    y = torch.arange(10, device=device).repeat_interleave(n_per_class)
    x = model.sample((len(y), 3, 32, 32), num_steps=steps, cond=y, device=device)
    vutils.save_image((x.clamp(-1, 1) + 1) / 2, path, nrow=n_per_class)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--fake_data", action="store_true")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--kernel", default="energy", choices=["energy", "rbf", "imq", "exp"])
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--kernel_param", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--population", type=int, default=4)
    p.add_argument("--weight_bias", type=float, default=None)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--base", type=int, default=256, help="U-Net base channels")
    p.add_argument("--sample_every", type=int, default=10_000)
    p.add_argument("--sample_steps", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bf16", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))

    net = UNet(base=args.base, num_classes=10, distributional=not args.baseline)
    if args.baseline:
        model = DistributionalDiffusion(net, make_rho("energy", beta=2.0),
                                        LossConfig(population=1, lam=0.0, weight_bias=args.weight_bias))
    else:
        rho = make_rho(args.kernel, beta=args.beta, sigma=args.kernel_param, c=args.kernel_param)
        model = DistributionalDiffusion(net, rho, LossConfig(args.population, args.lam, args.weight_bias))
    model.to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"params: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M on {device}")

    batches = infinite(get_loader(args))
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, step / args.warmup)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=args.bf16):
            loss, stats = model.loss(x, cond=y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema(ema, model, args.ema)

        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.4f} conf {stats['confinement']:.4f} "
                  f"inter {stats['interaction']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if step % args.sample_every == 0 or step == args.steps:
            save_grid(ema, out / f"samples_{step:07d}.png", args.sample_steps, device)
            torch.save({"ema": ema.state_dict(), "model": model.state_dict(),
                        "opt": opt.state_dict(), "step": step, "config": vars(args)},
                       out / "checkpoint.pt")


if __name__ == "__main__":
    main()
