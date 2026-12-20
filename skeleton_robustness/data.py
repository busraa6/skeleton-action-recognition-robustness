"""NTU RGB+D 60 skeletons: loading the official splits and resampling to a fixed number of frames.

The input files are the standard preprocessed NTU60_CS.npz (cross-subject) and NTU60_CV.npz (cross-view)
with arrays x_train, y_train, x_test, y_test. Each x is (N, 300, 150): up to 300 frames, then two bodies x 25
joints x 3 coordinates in metres, translated so that the middle of the spine of the first frame is at the
origin, padded with zeros after the last frame. Labels are one-hot over 60 actions.

Every sequence is resampled once to STORE_FRAMES frames over its valid length and kept as float16. The model
input of INPUT_FRAMES frames is cut from this copy on the GPU (random window for training, the whole sequence
for testing, the first part of the sequence for the early-observation test).
"""

import time
from pathlib import Path

import numpy as np

STORE_FRAMES = 128
PROTOCOLS = {"xsub": "NTU60_CS.npz", "xview": "NTU60_CV.npz"}


def find_npz(protocol: str, root="/kaggle/input") -> Path:
    name = PROTOCOLS[protocol]
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def valid_lengths(x: np.ndarray) -> np.ndarray:
    """Number of frames up to the last frame with any non-zero joint, for x of shape (N, T, F)."""
    nonzero = np.abs(x).sum(-1) > 0
    last = x.shape[1] - 1 - np.argmax(nonzero[:, ::-1], axis=1)
    return np.where(nonzero.any(1), last + 1, 1)


def resample(x: np.ndarray, lengths: np.ndarray, frames: int) -> np.ndarray:
    """Linear interpolation of each sequence's valid frames to `frames` frames. x: (N, T, F)."""
    pos = (np.arange(frames) + 0.5)[None, :] * lengths[:, None] / frames - 0.5
    pos = np.clip(pos, 0, (lengths - 1)[:, None])
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, (lengths - 1)[:, None])
    w = (pos - lo)[..., None].astype(np.float32)
    a = np.take_along_axis(x, lo[..., None], axis=1)
    b = np.take_along_axis(x, hi[..., None], axis=1)
    return a * (1 - w) + b * w


def to_tensor_layout(x: np.ndarray) -> np.ndarray:
    """(N, T, 150) -> (N, 3, T, 25, 2), the layout used by the models."""
    n, t, _ = x.shape
    return x.reshape(n, t, 2, 25, 3).transpose(0, 4, 1, 3, 2)


def prepare(protocol: str, out_dir: Path, chunk: int = 2000, log=print) -> dict:
    """Load one protocol, resample, and save float16 arrays plus labels and lengths to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done = out_dir / f"{protocol}_test_y.npy"
    if done.exists():
        return {s: np.load(out_dir / f"{protocol}_{s}_len.npy").size for s in ("train", "test")}
    src = find_npz(protocol)
    log(f"loading {src}")
    t0 = time.time()
    npz = np.load(src)
    sizes = {}
    for split in ("train", "test"):
        x = npz[f"x_{split}"]
        y = np.argmax(npz[f"y_{split}"], axis=1).astype(np.int16)
        log(f"{protocol} {split}: x {x.shape} {x.dtype}, {len(y)} labels, loaded in {time.time() - t0:.0f} s")
        lengths = valid_lengths(x)
        out = np.lib.format.open_memmap(out_dir / f"{protocol}_{split}_x.npy", mode="w+", dtype=np.float16,
                                        shape=(len(x), 3, STORE_FRAMES, 25, 2))
        for s in range(0, len(x), chunk):
            seq = resample(x[s:s + chunk].astype(np.float32), lengths[s:s + chunk], STORE_FRAMES)
            out[s:s + chunk] = to_tensor_layout(seq).astype(np.float16)
        out.flush()
        del out, x
        np.save(out_dir / f"{protocol}_{split}_len.npy", lengths.astype(np.int16))
        np.save(out_dir / f"{protocol}_{split}_y.npy", y)
        sizes[split] = len(y)
        log(f"{protocol} {split}: frames median {np.median(lengths):.0f}, range {lengths.min()}-{lengths.max()}; "
            f"two bodies in {two_body_share(out_dir, protocol, split):.1%} of samples")
    return sizes


def two_body_share(out_dir: Path, protocol: str, split: str) -> float:
    x = np.load(Path(out_dir) / f"{protocol}_{split}_x.npy", mmap_mode="r")
    second = np.abs(np.asarray(x[:, :, :, :, 1], dtype=np.float32)).sum(axis=(1, 2, 3))
    return float((second > 0).mean())


def load(protocol: str, split: str, data_dir: Path):
    d = Path(data_dir)
    x = np.load(d / f"{protocol}_{split}_x.npy", mmap_mode="r")
    y = np.load(d / f"{protocol}_{split}_y.npy").astype(np.int64)
    return x, y
