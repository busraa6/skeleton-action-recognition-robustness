"""Batched GPU transforms on skeleton tensors of shape (N, 3, T, V, M), coordinates in metres.

All random choices take a torch.Generator so that every test corruption is identical across models.
"""

import math

import torch

from .graph import NUM_JOINTS, PARTS

INPUT_FRAMES = 64


def _rand(n, gen, device):
    return torch.rand(n, generator=gen, device=device)


def window(x, start, length, frames=INPUT_FRAMES):
    """Cut the window [start, start + length) of each sequence (fractions of its length) and resample it
    linearly to `frames` frames. start, length: (N,) tensors in [0, 1]."""
    n, c, t, v, m = x.shape
    pos = start[:, None] * t + (torch.arange(frames, device=x.device) + 0.5)[None] * (length[:, None] * t / frames) - 0.5
    pos = pos.clamp(0, t - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=t - 1)
    w = (pos - lo).to(x.dtype).view(n, 1, frames, 1, 1)

    def take(idx):
        return torch.gather(x, 2, idx.view(n, 1, frames, 1, 1).expand(n, c, frames, v, m))

    return take(lo) * (1 - w) + take(hi) * w


def full(x, frames=INPUT_FRAMES):
    n = x.shape[0]
    return window(x, torch.zeros(n, device=x.device), torch.ones(n, device=x.device), frames)


def rotation_matrix(ax, ay, az):
    """Rotation matrices for angles (radians) about the x, y (vertical) and z axes, each (N,)."""
    cx, sx, cy, sy, cz, sz = ax.cos(), ax.sin(), ay.cos(), ay.sin(), az.cos(), az.sin()
    one, zero = torch.ones_like(ax), torch.zeros_like(ax)
    rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).view(-1, 3, 3)
    ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).view(-1, 3, 3)
    rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).view(-1, 3, 3)
    return rz @ ry @ rx


def rotate(x, ax, ay, az):
    r = rotation_matrix(ax, ay, az).to(x.dtype)
    return torch.einsum("nij,njtvm->nitvm", r, x)


def present(x):
    """1 where a body is present in a frame, 0 for the zero padding of absent bodies: (N, 1, T, 1, M)."""
    return (x.abs().sum(dim=(1, 3), keepdim=True) > 0).to(x.dtype)


# ---- corruptions -------------------------------------------------------------------------------------------

def viewpoint(x, degrees, gen=None):
    """Rotate every sequence by `degrees` about the vertical axis (a camera moved around the person)."""
    n = x.shape[0]
    a = torch.full((n,), math.radians(degrees), device=x.device)
    z = torch.zeros(n, device=x.device)
    return rotate(x, z, a, z)


def noise(x, sigma, gen=None):
    """Independent Gaussian noise with standard deviation sigma (metres) on every coordinate."""
    eps = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
    return x + sigma * eps * present(x)


def joint_dropout(x, k, gen=None):
    """Set k random joints of each sequence to zero in every frame (missing joints)."""
    n, v = x.shape[0], x.shape[3]
    order = torch.rand(n, v, generator=gen, device=x.device).argsort(1)
    keep = torch.ones(n, v, device=x.device, dtype=x.dtype)
    keep.scatter_(1, order[:, :k], 0)
    return x * keep.view(n, 1, 1, v, 1)


def occlude(x, part, gen=None):
    """Set all joints of one body part to zero in every frame."""
    keep = torch.ones(NUM_JOINTS, device=x.device, dtype=x.dtype)
    keep[PARTS[part]] = 0
    return x * keep.view(1, 1, 1, -1, 1)


def freeze(x, fraction, gen=None):
    """The sensor stops for a block of `fraction` of the frames at a random position: those frames repeat
    the last frame before the block."""
    n, t = x.shape[0], x.shape[2]
    b = max(1, round(fraction * t))
    start = 1 + (torch.rand(n, generator=gen, device=x.device) * (t - b)).long().clamp(max=t - b - 1)
    idx = torch.arange(t, device=x.device).expand(n, t)
    inside = (idx >= start[:, None]) & (idx < start[:, None] + b)
    idx = torch.where(inside, (start - 1)[:, None].expand(n, t), idx)
    c, v, m = x.shape[1], x.shape[3], x.shape[4]
    return torch.gather(x, 2, idx.view(n, 1, t, 1, 1).expand(n, c, t, v, m))


# ---- training augmentation ---------------------------------------------------------------------------------

def augment(x, gen=None, robust=False):
    """Training input from stored sequences (N, 3, T_store, V, M).

    standard: a random window covering 50-100% of the sequence, resampled to INPUT_FRAMES, and a random
              rotation of up to 0.3 rad (17 degrees) about each axis.
    robust:   in addition, rotation about the vertical axis of up to 45 degrees, and with probability 0.5 one
              random corruption per sequence: Gaussian noise (sigma up to 5 cm), 1-8 missing joints, one
              occluded body part, or a frozen block of 10-50% of the frames.
    """
    n, dev = x.shape[0], x.device
    length = 0.5 + 0.5 * _rand(n, gen, dev)
    start = (1 - length) * _rand(n, gen, dev)
    x = window(x, start, length)
    lim = 0.3
    ax, ay, az = ((_rand(n, gen, dev) * 2 - 1) * lim for _ in range(3))
    if robust:
        ay = (_rand(n, gen, dev) * 2 - 1) * math.radians(45)
    x = rotate(x, ax, ay, az)
    if robust:
        x = _random_corruption(x, gen)
    return x


def _random_corruption(x, gen):
    n, dev = x.shape[0], x.device
    kind = (torch.rand(n, generator=gen, device=dev) * 8).long()  # 0-3: one corruption each, 4-7: none
    out = x.clone()
    sel = kind == 0
    if sel.any():
        s = sel.sum().item()
        sigma = (torch.rand(s, generator=gen, device=dev) * 0.05).view(s, 1, 1, 1, 1).to(x.dtype)
        xs = x[sel]
        out[sel] = xs + sigma * torch.randn(xs.shape, generator=gen, device=dev, dtype=x.dtype) * present(xs)
    sel = kind == 1
    if sel.any():
        xs = x[sel]
        s, v = xs.shape[0], xs.shape[3]
        k = 1 + (torch.rand(s, generator=gen, device=dev) * 8).long()
        rank = torch.rand(s, v, generator=gen, device=dev).argsort(1).argsort(1)
        keep = (rank >= k[:, None]).to(x.dtype)
        out[sel] = xs * keep.view(s, 1, 1, v, 1)
    sel = kind == 2
    if sel.any():
        xs = x[sel]
        parts = list(PARTS)
        choice = (torch.rand(xs.shape[0], generator=gen, device=dev) * len(parts)).long()
        keep = torch.ones(xs.shape[0], NUM_JOINTS, device=dev, dtype=x.dtype)
        for i, p in enumerate(parts):
            rows = (choice == i).nonzero(as_tuple=True)[0]
            if len(rows):
                keep[rows[:, None], torch.tensor(PARTS[p], device=dev)[None]] = 0
        out[sel] = xs * keep.view(-1, 1, 1, NUM_JOINTS, 1)
    sel = kind == 3
    if sel.any():
        frac = 0.1 + 0.4 * torch.rand(1, generator=gen, device=dev).item()
        out[sel] = freeze(x[sel], frac, gen)
    return out


CORRUPTIONS = {
    "viewpoint": viewpoint,
    "noise": noise,
    "joint_dropout": joint_dropout,
    "occlusion": occlude,
    "freeze": freeze,
}
