"""README figures.

    python -m skeleton_robustness.plots --results results --figures docs/figures
    python -m skeleton_robustness.plots --skeleton --data cache --figures docs/figures   # needs the data
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .graph import ACTIONS, INWARD, PARTS  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})
MODEL_COLOR = {"stgcn": BLUE, "ctrgcn": ORANGE}
MODEL_NAME = {"stgcn": "ST-GCN", "ctrgcn": "CTR-GCN"}
AUG_STYLE = {"standard": "-", "robust": "--"}
AUG_NAME = {"standard": "standard training", "robust": "corruption-aware training"}

PANELS = [
    ("viewpoint", "Viewpoint rotation", "rotation about the vertical axis (degrees)", 0),
    ("noise", "Coordinate noise", "noise standard deviation (cm)", 0),
    ("joint_dropout", "Missing joints", "joints set to zero", 0),
    ("freeze", "Frozen frames", "share of frames frozen (%)", 0),
    ("early", "Early observation", "share of the action observed (%)", 1.0),
]


def _read(results):
    import csv
    with open(Path(results) / "robustness.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["top1"] = float(r["top1"]) * 100
    return rows


def robustness(results, fig_dir, protocol="xsub"):
    rows = [r for r in _read(results) if r["protocol"] == protocol]
    runs = sorted({(r["model"], r["aug"]) for r in rows}, key=lambda k: (k[1] != "standard", k[0] != "stgcn"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, (kind, title, xlabel, clean_x) in zip(axes.flat, PANELS):
        for model, aug in runs:
            clean = next(r["top1"] for r in rows if r["model"] == model and r["aug"] == aug and r["condition"] == "clean")
            pts = [(clean_x, clean)] + [(float(r["level"]), r["top1"]) for r in rows
                                        if r["model"] == model and r["aug"] == aug and r["condition"] == kind]
            pts.sort()
            xs = np.array([p[0] for p in pts])
            if kind == "noise":
                xs = xs * 100
            if kind in ("freeze", "early"):
                xs = xs * 100
            ax.plot(xs, [p[1] for p in pts], AUG_STYLE[aug], color=MODEL_COLOR[model], lw=2, marker="o", ms=4,
                    label=f"{MODEL_NAME[model]}, {AUG_NAME[aug]}")
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 100)
        ax.set_ylabel("top-1 accuracy (%)")
    ax = axes.flat[5]
    parts = list(PARTS)
    width = 0.8 / len(runs)
    for i, (model, aug) in enumerate(runs):
        vals = [next(r["top1"] for r in rows if r["model"] == model and r["aug"] == aug
                     and r["condition"] == "occlusion" and r["level"] == p) for p in parts]
        ax.bar(np.arange(len(parts)) + (i - (len(runs) - 1) / 2) * width, vals, width * 0.92,
               color=MODEL_COLOR[model], alpha=1.0 if aug == "standard" else 0.45)
    ax.set_xticks(np.arange(len(parts)), [p.replace(" and ", " &\n") for p in parts])
    ax.set_title("Occluded body part", loc="left")
    ax.set_ylim(0, 100)
    ax.set_ylabel("top-1 accuracy (%)")
    ax.grid(axis="x", visible=False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(runs), bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(Path(fig_dir) / "robustness.png")
    plt.close(fig)


def per_class(results, fig_dir, run="xsub_ctrgcn_standard", other="xsub_stgcn_standard", n=15):
    pc = json.loads((Path(results) / "per_class.json").read_text())
    acc = np.array(pc[run]["accuracy"]) * 100
    acc2 = np.array(pc[other]["accuracy"]) * 100
    order = np.argsort(acc)[:n][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    y = np.arange(n)
    ax.barh(y + 0.2, acc[order], 0.38, color=ORANGE, label="CTR-GCN")
    ax.barh(y - 0.2, acc2[order], 0.38, color=BLUE, label="ST-GCN")
    ax.set_yticks(y, [ACTIONS[i] for i in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("top-1 accuracy (%)")
    ax.set_title(f"The {n} hardest actions (cross-subject, standard training)", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.savefig(Path(fig_dir) / "hardest_actions.png")
    plt.close(fig)


def skeleton(data_dir, fig_dir, label=None, index=None):
    """One test sequence of the cross-subject split, clean and under each corruption (front view)."""
    import torch

    from . import transforms as T
    from .data import load
    x, y = load("xsub", "test", data_dir)
    if index is None:
        index = int(np.flatnonzero(y == (label if label is not None else ACTIONS.index("throw")))[3])
    seq = T.full(torch.tensor(np.asarray(x[index:index + 1], dtype=np.float32)))
    gen = torch.Generator()
    gen.manual_seed(0)
    views = [("clean", seq), ("rotated 45°", T.viewpoint(seq, 45)), ("noise 5 cm", T.noise(seq, 0.05, gen)),
             ("5 joints missing", T.joint_dropout(seq, 5, gen)), ("left arm occluded", T.occlude(seq, "left arm"))]
    frames = [16, 32, 48]
    fig, axes = plt.subplots(len(frames), len(views), figsize=(2.3 * len(views), 2.3 * len(frames)))
    for col, (name, s) in enumerate(views):
        s = s[0, :, :, :, 0].numpy()  # (3, T, V), first body
        for row, f in enumerate(frames):
            ax = axes[row, col]
            px, py = s[0, f], s[1, f]
            missing = np.abs(s[:, f]).sum(0) == 0
            for a, b in INWARD:
                if not (missing[a] or missing[b]):
                    ax.plot([px[a], px[b]], [py[a], py[b]], color=INK2, lw=1.6)
            ax.scatter(px[~missing], py[~missing], s=10, color=BLUE, zorder=3)
            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(-1.1, 0.9)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row == 0:
                ax.set_title(name, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"frame {f}", color=INK2)
    fig.suptitle(f'Test sequence "{ACTIONS[int(y[index])]}" under the corruptions (front view, first body)',
                 color=INK, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(Path(fig_dir) / "corruptions.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="docs/figures")
    ap.add_argument("--skeleton", action="store_true")
    ap.add_argument("--data", default="cache")
    a = ap.parse_args()
    Path(a.figures).mkdir(parents=True, exist_ok=True)
    if a.skeleton:
        skeleton(a.data, a.figures)
        return
    robustness(a.results, a.figures)
    per_class(a.results, a.figures)


if __name__ == "__main__":
    main()
