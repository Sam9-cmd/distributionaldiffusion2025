"""Denoiser networks.

Both networks follow the paper's recipe for turning a denoiser into a
generator: concatenate the noise xi to x_t (last dim for vectors, channel dim
for images) and leave the rest of the architecture unchanged.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Standard sinusoidal embedding. t is expected in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = 1000.0 * t[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _mlp(in_dim, hidden, n_layers):
    layers, d = [], in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.GELU()]
        d = hidden
    return nn.Sequential(*layers)


class ToyMLP(nn.Module):
    """The 2D architecture from App. I.1 (widths are configurable).

    time  -> sinusoidal emb -> 2-layer MLP -> 4 layers ┐
                                                       ├─ concat -> 4 layers -> linear -> x0_hat
    [x_t, xi]              ->                 4 layers ┘
    """

    noise_dim = -1  # concatenate xi along the feature axis

    def __init__(self, data_dim=2, distributional=True, hidden=64,
                 time_emb_dim=128, time_hidden=256):
        super().__init__()
        self.data_dim = data_dim
        self.noise_channels = data_dim if distributional else 0
        self.time_emb_dim = time_emb_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_hidden), nn.GELU(),
            nn.Linear(time_hidden, time_hidden),
        )
        self.t_branch = _mlp(time_hidden, hidden, 4)
        self.x_branch = _mlp(data_dim + self.noise_channels, hidden, 4)
        self.trunk = _mlp(2 * hidden, hidden, 4)
        self.out = nn.Linear(hidden, data_dim)

    def forward(self, x_t, t, xi=None, cond=None):
        h_t = self.t_branch(self.time_mlp(timestep_embedding(t, self.time_emb_dim)))
        inp = x_t if xi is None else torch.cat([x_t, xi], dim=-1)
        h_x = self.x_branch(inp)
        return self.out(self.trunk(torch.cat([h_t, h_x], dim=-1)))


# ---------------------------------------------------------------------------
# U-Net for images (App. I.2): channel mults (1, 2, 2, 2), 2 res blocks per
# level, attention at 16x16 and in the bottleneck, adaptive RMSNorm for
# conditioning on time (+ class label).
# ---------------------------------------------------------------------------

class AdaRMSNorm(nn.Module):
    def __init__(self, channels, cond_dim):
        super().__init__()
        self.to_scale_shift = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.to_scale_shift.weight)
        nn.init.zeros_(self.to_scale_shift.bias)

    def forward(self, x, c):
        x = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-6)
        scale, shift = self.to_scale_shift(c)[:, :, None, None].chunk(2, dim=1)
        return x * (1 + scale) + shift


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, cond_dim, dropout=0.1):
        super().__init__()
        self.norm1 = AdaRMSNorm(c_in, cond_dim)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2 = AdaRMSNorm(c_out, cond_dim)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, c):
        h = self.conv1(F.gelu(self.norm1(x, c)))
        h = self.conv2(self.drop(F.gelu(self.norm2(h, c))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, channels, cond_dim, heads=8):
        super().__init__()
        self.norm = AdaRMSNorm(channels, cond_dim)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x, c):
        b, ch, h, w = x.shape
        seq = self.norm(x, c).flatten(2).transpose(1, 2)
        out, _ = self.attn(seq, seq, seq, need_weights=False)
        return x + out.transpose(1, 2).reshape(b, ch, h, w)


class Level(nn.Module):
    """A list of ResBlocks with optional attention after each one."""

    def __init__(self, chans, cond_dim, attn, dropout):
        super().__init__()
        self.blocks = nn.ModuleList(ResBlock(a, b, cond_dim, dropout) for a, b in chans)
        self.attns = nn.ModuleList(
            SelfAttention(b, cond_dim) if attn else nn.Identity() for _, b in chans)

    def forward(self, x, c, skips=None, collect=None):
        for block, attn in zip(self.blocks, self.attns):
            if skips is not None:
                x = torch.cat([x, skips.pop()], dim=1)
            x = block(x, c)
            x = attn(x, c) if isinstance(attn, SelfAttention) else x
            if collect is not None:
                collect.append(x)
        return x


class UNet(nn.Module):
    noise_dim = 1  # concatenate xi along channels

    def __init__(self, in_channels=3, base=128, mults=(1, 2, 2, 2), blocks_per_level=2,
                 attn_resolutions=(16,), image_size=32, num_classes=None,
                 distributional=True, dropout=0.1):
        super().__init__()
        self.in_channels = in_channels
        self.noise_channels = in_channels if distributional else 0
        cond_dim = 4 * base
        self.base = base

        self.time_mlp = nn.Sequential(nn.Linear(base, cond_dim), nn.GELU(),
                                      nn.Linear(cond_dim, cond_dim))
        self.class_emb = nn.Embedding(num_classes, cond_dim) if num_classes else None

        self.stem = nn.Conv2d(in_channels + self.noise_channels, base, 3, padding=1)

        chans = [base * m for m in mults]
        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        skip_chans, c, res = [base], base, image_size
        for i, ch in enumerate(chans):
            pairs = []
            for _ in range(blocks_per_level):
                pairs.append((c, ch))
                c = ch
                skip_chans.append(c)
            self.down.append(Level(pairs, cond_dim, res in attn_resolutions, dropout))
            last = i == len(chans) - 1
            self.downsample.append(nn.Identity() if last else nn.Conv2d(c, c, 3, stride=2, padding=1))
            if not last:
                skip_chans.append(c)
                res //= 2

        self.mid = Level([(c, c), (c, c)], cond_dim, attn=True, dropout=dropout)

        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for i, ch in reversed(list(enumerate(chans))):
            pairs = []
            for _ in range(blocks_per_level + 1):
                pairs.append((c + skip_chans.pop(), ch))
                c = ch
            self.up.append(Level(pairs, cond_dim, res in attn_resolutions, dropout))
            first = i == 0
            self.upsample.append(nn.Identity() if first else nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)))
            if not first:
                res *= 2

        self.out_norm = AdaRMSNorm(c, cond_dim)
        self.out = nn.Conv2d(c, in_channels, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_t, t, xi=None, cond=None):
        c = self.time_mlp(timestep_embedding(t, self.base))
        if self.class_emb is not None and cond is not None:
            c = c + self.class_emb(cond)

        h = self.stem(x_t if xi is None else torch.cat([x_t, xi], dim=1))
        skips = [h]
        for level, down in zip(self.down, self.downsample):
            h = level(h, c, collect=skips)
            if not isinstance(down, nn.Identity):
                h = down(h)
                skips.append(h)

        h = self.mid(h, c)

        for level, up in zip(self.up, self.upsample):
            h = level(h, c, skips=skips)
            h = up(h)

        return self.out(F.gelu(self.out_norm(h, c)))
