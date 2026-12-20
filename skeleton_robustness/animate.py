"""Animated skeleton figures from demo.npz (written by demo.py on Kaggle). Light: runs on a laptop CPU.

    python -m skeleton_robustness.animate --demo demo --figures docs/figures

corruptions.gif  one action, clean and under five corruptions, with each model's prediction
early.gif        three actions as they unfold, with the prediction after each part observed
gallery.png      every showcase action as a motion trail, with the probability of the true class
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from .graph import ACTIONS, INWARD  # noqa: E402
from .plots import BLUE, GRID, INK, INK2, MODEL_COLOR, ORANGE  # noqa: E402

BONE = ["#2f3b52", "#8f6ad8"]  # first and second body
GHOST = "#c9ced6"
GOOD, BAD = "#1f9d55", "#d6334a"
FPS = 16
RUN_NAME = {"xsub_stgcn_standard": "ST-GCN", "xsub_ctrgcn_standard": "CTR-GCN",
            "xsub_stgcn_robust": "ST-GCN, corruption-aware", "xsub_ctrgcn_robust": "CTR-GCN, corruption-aware"}
VIEW_NAME = {"clean": "clean", "viewpoint": "camera moved {:g}°", "noise": "noise {:g} cm",
             "joint_dropout": "{:g} joints missing", "occlusion": "{} occluded", "freeze": "{:g}% of frames frozen"}


def view_title(kind, level):
    if kind == "noise":
        level = level * 100
    if kind == "freeze":
        level = level * 100
    return VIEW_NAME[kind].format(level) if level is not None else VIEW_NAME[kind]


# ---- drawing ------------------------------------------------------------------------------------------------

def project(x, yaw=-30, pitch=12):
    """Orthographic camera looking slightly from the side and above. x: (3, ...) -> (2, ...)."""
    a, b = math.radians(yaw), math.radians(pitch)
    px = math.cos(a) * x[0] + math.sin(a) * x[2]
    pz = -math.sin(a) * x[0] + math.cos(a) * x[2]
    py = math.cos(b) * x[1] - math.sin(b) * pz
    return np.stack([px, py])


class Skeleton:
    """Line and marker artists for up to two bodies; `set(frame)` with frame (3, V, M)."""

    def __init__(self, ax, colors=BONE, lw=2.2, ms=3.2, alpha=1.0, zorder=3):
        self.lines = [[ax.plot([], [], color=c, lw=lw, alpha=alpha, solid_capstyle="round", zorder=zorder)[0]
                       for _ in INWARD] for c in colors]
        self.dots = [ax.plot([], [], "o", color=c, ms=ms, alpha=alpha, zorder=zorder + 1)[0] for c in colors]

    def set(self, frame):
        p = project(frame)
        present = np.abs(frame).sum(0) > 0  # (V, M); zeroed joints are missing
        for m in range(len(self.dots)):
            ok = present[:, m] if m < frame.shape[2] else np.zeros(frame.shape[1], bool)
            for line, (a, b) in zip(self.lines[m], INWARD):
                if ok[a] and ok[b]:
                    line.set_data([p[0, a, m], p[0, b, m]], [p[1, a, m], p[1, b, m]])
                else:
                    line.set_data([], [])
            self.dots[m].set_data(p[0, ok, m], p[1, ok, m])
        return [*sum(self.lines, []), *self.dots]


def stage(ax, seqs, pad=0.12):
    """Square limits that hold every frame of every sequence in `seqs`, a bare floor line, no axes."""
    pts = np.concatenate([project(s).reshape(2, -1)[:, np.abs(s).sum(0).reshape(-1) > 0] for s in seqs], 1)
    lo, hi = pts.min(1), pts.max(1)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 + pad
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.axhline(lo[1] - 0.03, color=GRID, lw=1.2, zorder=1)
    ax.set_aspect("equal")
    ax.axis("off")


def frames_of(x):
    """(3, T, V, M) -> list of (3, V, M)."""
    return [x[:, t] for t in range(x.shape[1])]


def pred_line(p, label):
    k = int(p.argmax())
    ok = k == label
    return ok, f"{ACTIONS[k]} {p[k] * 100:.0f}%"


# ---- figures ------------------------------------------------------------------------------------------------

def load_demo(demo_dir):
    meta = json.loads((Path(demo_dir) / "demo.json").read_text())
    data = np.load(Path(demo_dir) / "demo.npz")
    return meta, {k: data[k].astype(np.float32) for k in data.files}


def sample(meta, action):
    return next(s for s in meta["samples"] if s["action"] == action)


def corruptions_gif(meta, data, out, action="throw", runs=("xsub_stgcn_standard", "xsub_ctrgcn_standard",
                                                             "xsub_ctrgcn_robust")):
    s = sample(meta, action)
    key, label = s["key"], s["label"]
    views = data[f"{key}_views"]  # (n_views, 3, T, V, M)
    clean = views[0]
    runs = [r for r in runs if f"{key}_views_{r}" in data]
    n = len(views)
    cols = 3
    rows = math.ceil(n / cols)
    fig = plt.figure(figsize=(3.3 * cols, 3.9 * rows))
    fig.suptitle(f'One test sequence of "{action}" under each corruption, and what the models predict',
                 color=INK, fontsize=12, fontweight="bold", x=0.02, ha="left", y=0.995)
    artists = []
    for i, (kind, level) in enumerate(meta["views"]):
        ax = fig.add_axes([(i % cols) / cols + 0.01, 1 - (i // cols + 1) / rows + 0.115 / rows,
                           1 / cols - 0.02, 0.76 / rows])
        seqs = [views[i]] + ([clean] if kind != "viewpoint" else [])
        stage(ax, seqs)
        ax.set_title(view_title(kind, level), color=INK, fontsize=10.5, fontweight="bold")
        ghost = Skeleton(ax, colors=[GHOST, GHOST], lw=1.6, ms=0, zorder=2) if kind not in ("clean", "viewpoint") \
            else None
        body = Skeleton(ax)
        artists.append((ghost, body, i))
        for j, r in enumerate(runs):
            ok, text = pred_line(data[f"{key}_views_{r}"][i], label)
            y = 1 - (i // cols + 1) / rows + (0.095 - 0.03 * j) / rows
            x0 = (i % cols) / cols + 0.03
            fig.text(x0, y, "✓" if ok else "✗", color=GOOD if ok else BAD, fontsize=10, fontweight="bold",
                     va="center")
            fig.text(x0 + 0.022, y, f"{RUN_NAME[r]}: {text}", color=INK, fontsize=8.5, va="center")

    def update(t):
        out_ = []
        for ghost, body, i in artists:
            if ghost:
                out_ += ghost.set(clean[:, t])
            out_ += body.set(views[i][:, t])
        return out_

    anim = FuncAnimation(fig, update, frames=views.shape[2], blit=False)
    anim.save(out, writer=PillowWriter(fps=FPS), dpi=96)
    plt.close(fig)


def early_gif(meta, data, out, actions=("throw", "kick something", "falling"), run="xsub_ctrgcn_standard",
              compare=("xsub_stgcn_standard", "xsub_ctrgcn_standard"), top=5):
    samples = [sample(meta, a) for a in actions]
    steps = meta["early_steps"]
    fig, axes = plt.subplots(len(samples), 3, figsize=(11.5, 2.9 * len(samples)),
                             gridspec_kw={"width_ratios": [1, 1.35, 1.25]})
    axes = np.atleast_2d(axes)
    fig.suptitle("Recognising an action before it ends: the models see only the part observed so far",
                 color=INK, fontsize=12, fontweight="bold", x=0.02, ha="left")
    rows = []
    for r_i, (row, s) in enumerate(zip(axes, samples)):
        key, label = s["key"], s["label"]
        full = data[f"{key}_full"]
        ax0, ax1, ax2 = row
        stage(ax0, [full])
        trail = Skeleton(ax0, colors=[GHOST, GHOST], lw=1.4, ms=0, zorder=2)
        body = Skeleton(ax0)
        info = ax0.text(0.5, -0.04, "", transform=ax0.transAxes, ha="center", va="top", color=INK2, fontsize=9)
        ax0.set_title(f'"{s["action"]}"', color=INK, fontsize=10.5, fontweight="bold")

        bars = ax1.barh(np.arange(top)[::-1], np.zeros(top), 0.72, color=GHOST)
        ax1.set_xlim(0, 100)
        ax1.set_ylim(-0.6, top - 0.4)
        ax1.set_yticks([])
        ax1.grid(axis="y", visible=False)
        ax1.set_title(f"{RUN_NAME[run]}: top {top} after this much", loc="left", fontsize=9.5)
        labels = [ax1.text(1.5, y, "", va="center", fontsize=8.5, color=INK) for y in np.arange(top)[::-1]]
        if r_i == len(samples) - 1:
            ax1.set_xlabel("probability (%)")

        lines = {}
        for r in compare:
            lines[r], = ax2.plot([], [], color=MODEL_COLOR[r.split("_")[1]], lw=2, label=RUN_NAME[r])
        ax2.set_xlim(0, 100)
        ax2.set_ylim(0, 100)
        ax2.set_title("probability of the true action (%)", loc="left", fontsize=9.5)
        if r_i == 0:
            ax2.legend(loc="upper left", fontsize=8)
        if r_i == len(samples) - 1:
            ax2.set_xlabel("share of the action observed (%)")
        cursor = ax2.axvline(0, color=GRID, lw=1)
        rows.append((s, full, trail, body, info, bars, labels, lines, cursor))

    xs = np.arange(1, steps + 1) / steps * 100

    def update(t):
        out_ = []
        k = min(steps, math.ceil((t + 1) / (meta["input_frames"] / steps)))  # 1..steps
        for s, full, trail, body, info, bars, labels, lines, cursor in rows:
            key, label = s["key"], s["label"]
            out_ += trail.set(full[:, max(0, t - 6)])
            out_ += body.set(full[:, t])
            info.set_text(f"observed {k / steps * 100:.0f}%")
            p = data[f"{key}_early_{run}"][k - 1]
            order = np.argsort(p)[::-1][:top]
            for bar, lab, c in zip(bars, labels, order):
                bar.set_width(p[c] * 100)
                bar.set_color(ORANGE if c == label else GHOST)
                lab.set_text(f"{ACTIONS[c]}  {p[c] * 100:.0f}%")
            for r, line in lines.items():
                line.set_data(xs[:k], data[f"{key}_early_{r}"][:k, label] * 100)
            cursor.set_xdata([xs[k - 1]] * 2)
        return out_

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    frames = list(range(full.shape[1])) + [full.shape[1] - 1] * FPS  # hold the last frame for a second
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(out, writer=PillowWriter(fps=FPS), dpi=88)
    plt.close(fig)


def gallery(meta, data, out, cols=5, runs=("xsub_stgcn_standard", "xsub_ctrgcn_standard")):
    samples = meta["samples"]
    rows = math.ceil(len(samples) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 3.5 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, s in zip(axes.flat, samples):
        full = data[f"{s['key']}_full"]
        stage(ax, [full])
        t_all = full.shape[1]
        for j, t in enumerate(range(0, t_all, 8)):
            Skeleton(ax, lw=1.4, ms=0, alpha=0.08 + 0.3 * j / (t_all / 8), zorder=2).set(full[:, t])
        Skeleton(ax).set(full[:, t_all - 1])
        ax.set_title(s["action"], color=INK, fontsize=10.5, fontweight="bold")
        names = [(r, f"{s['key']}_views_{r}") for r in runs]
        probs = [f"{RUN_NAME[r]} {data[k][0, s['label']] * 100:.0f}%" for r, k in names if k in data]
        ax.text(0.5, -0.02, "\n".join(probs), transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
                color=INK2)
    fig.suptitle("Showcase test sequences (cross-subject) as motion trails, with each model's probability of "
                 "the true action", color=INK, fontsize=11.5, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=3.0)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="demo")
    ap.add_argument("--figures", default="docs/figures")
    ap.add_argument("--action", default="throw")
    a = ap.parse_args()
    fig_dir = Path(a.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)
    meta, data = load_demo(a.demo)
    gallery(meta, data, fig_dir / "gallery.png")
    corruptions_gif(meta, data, fig_dir / "corruptions.gif", action=a.action)
    early_gif(meta, data, fig_dir / "early.gif")
    for f in ("gallery.png", "corruptions.gif", "early.gif"):
        print(f"{fig_dir / f}: {(fig_dir / f).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
