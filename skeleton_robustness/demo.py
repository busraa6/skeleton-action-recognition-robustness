"""Predictions of the trained models on a few cross-subject test sequences, for the animated README figures.

    python -m skeleton_robustness.demo --runs <dir with the trained runs> --out demo

For each chosen action, the first test sequence that the standard CTR-GCN classifies correctly on clean input
is kept. It is shown to every cross-subject model clean, under six corruptions, and while the action unfolds
(the model sees only the first k/32 of the sequence). Writes demo/demo.npz (model inputs and class
probabilities, a few MB) and demo/demo.json (index of its contents); animate.py renders them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import transforms as T
from .data import STORE_FRAMES, find_npz, resample, to_tensor_layout, valid_lengths
from .graph import ACTIONS
from .models import Model

SHOWCASE = ["throw", "kick something", "jump up", "hand waving", "pick up", "falling", "cheer up", "hugging",
            "punch other person", "sit down"]
VIEWS = [("clean", None), ("viewpoint", 90), ("noise", 0.05), ("joint_dropout", 5), ("occlusion", "right arm"),
         ("freeze", 0.5)]
EARLY_STEPS = 32
RUNS = ["xsub_stgcn_standard", "xsub_ctrgcn_standard", "xsub_stgcn_robust", "xsub_ctrgcn_robust"]


def load_models(runs_dir, device):
    models = {}
    for name in RUNS:
        hits = sorted(Path(runs_dir).rglob(f"{name}/model.pt"))
        if not hits:
            print(f"missing {name}, skipped")
            continue
        m = Model(name.split("_")[1]).to(device).eval()
        m.load_state_dict(torch.load(hits[0], map_location=device))
        models[name] = m
    return models


@torch.no_grad()
def probs(models, x):
    return {name: torch.softmax(m(x).float(), 1).cpu().numpy() for name, m in models.items()}


def build_views(seq, seed=1234):
    """Model inputs (len(VIEWS), 3, 64, 25, 2) for one stored sequence (1, 3, STORE_FRAMES, 25, 2)."""
    out = []
    for kind, level in VIEWS:
        gen = torch.Generator(device=seq.device)
        gen.manual_seed(seed)
        x = T.full(seq)
        out.append(x if kind == "clean" else T.CORRUPTIONS[kind](x, level, gen))
    return torch.cat(out)


def build_early(seq):
    n = EARLY_STEPS
    p = torch.arange(1, n + 1, device=seq.device, dtype=torch.float32) / n
    return T.window(seq.expand(n, *seq.shape[1:]), torch.zeros(n, device=seq.device), p)


def export(models, chosen, out):
    """chosen: list of (action, test index, stored sequence (1, 3, STORE_FRAMES, 25, 2) on the model device)."""
    arrays, entries = {}, []
    for k, (action, idx, seq) in enumerate(chosen):
        views = build_views(seq)
        early = build_early(seq)
        arrays[f"s{k}_views"] = views.cpu().numpy().astype(np.float16)
        arrays[f"s{k}_full"] = T.full(seq)[0].cpu().numpy().astype(np.float16)
        for name, p in probs(models, views).items():
            arrays[f"s{k}_views_{name}"] = p.astype(np.float16)
        for name, p in probs(models, early).items():
            arrays[f"s{k}_early_{name}"] = p.astype(np.float16)
        entries.append({"key": f"s{k}", "action": action, "label": ACTIONS.index(action), "test_index": idx})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "demo.npz", **arrays)
    meta = {"protocol": "xsub", "runs": list(models), "views": [[k, v] for k, v in VIEWS],
            "early_steps": EARLY_STEPS, "input_frames": T.INPUT_FRAMES, "samples": entries,
            "selection": "first cross-subject test sequence of each action that the standard CTR-GCN "
                         "classifies correctly on clean input"}
    (out / "demo.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out / 'demo.npz'} ({(out / 'demo.npz').stat().st_size / 1e6:.1f} MB), {len(entries)} samples")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="demo")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(a.runs, device)
    assert "xsub_ctrgcn_standard" in models, "the standard CTR-GCN run is needed to choose the sequences"

    npz = np.load(find_npz("xsub"))
    y = np.argmax(npz["y_test"], 1)
    x_raw = npz["x_test"]
    chosen = []
    for action in SHOWCASE:
        c = ACTIONS.index(action)
        for tried, i in enumerate(np.flatnonzero(y == c), 1):
            raw = x_raw[i:i + 1].astype(np.float32)
            stored = to_tensor_layout(resample(raw, valid_lengths(raw), STORE_FRAMES))
            seq = torch.from_numpy(np.ascontiguousarray(stored)).to(device)
            if probs({"m": models["xsub_ctrgcn_standard"]}, T.full(seq))["m"][0].argmax() == c:
                chosen.append((action, int(i), seq))
                print(f"{action}: test index {i} ({tried} tried)")
                break

    export(models, chosen, a.out)


if __name__ == "__main__":
    main()
