"""Robustness of trained models: test accuracy under corrupted skeletons.

    python -m skeleton_robustness.evaluate --run runs/xsub_ctrgcn_standard --data cache
    python -m skeleton_robustness.evaluate --merge --runs runs --out results

Every corruption is drawn from a generator seeded per condition and the test batches are always in the same
order, so all models see exactly the same corrupted sequences.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import transforms as T
from .data import load
from .graph import PARTS
from .models import Model
from .train import log, predict, to_tensor, topk

CONDITIONS = (
    [("clean", None)]
    + [("viewpoint", d) for d in (15, 30, 45, 60, 90)]
    + [("noise", s) for s in (0.01, 0.02, 0.05, 0.1)]
    + [("joint_dropout", k) for k in (1, 3, 5, 10)]
    + [("occlusion", p) for p in PARTS]
    + [("freeze", f) for f in (0.1, 0.25, 0.5)]
    + [("early", p) for p in (0.25, 0.5, 0.75)]
)


def make_view(kind, level, seed=1234, device="cuda"):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def view(xb, i):
        n = xb.shape[0]
        if kind == "early":  # only the first `level` of the action has been observed
            return T.window(xb, torch.zeros(n, device=xb.device), torch.full((n,), level, device=xb.device))
        x = T.full(xb)
        if kind == "clean":
            return x
        return T.CORRUPTIONS[kind](x, level, gen)

    return view


def evaluate_run(run: Path, data_dir, cache=None):
    """Evaluate one trained run under every condition; writes robustness.csv and per_class.json into the run."""
    s = json.loads((run / "summary.json").read_text())
    cache = {} if cache is None else cache
    if s["protocol"] not in cache:
        x, y = load(s["protocol"], "test", data_dir)
        cache[s["protocol"]] = (to_tensor(x), y)
    x, y = cache[s["protocol"]]
    model = Model(s["model"]).cuda()
    model.load_state_dict(torch.load(run / "model.pt", map_location="cuda"))
    rows, per_class = [], {}
    for kind, level in CONDITIONS:
        logits = predict(model, x, view=make_view(kind, level))
        row = {"run": s["run"], "protocol": s["protocol"], "model": s["model"], "aug": s["aug"],
               "condition": kind, "level": "" if level is None else level,
               "top1": round(topk(logits, y, 1), 4), "top5": round(topk(logits, y, 5), 4)}
        rows.append(row)
        if kind == "clean":
            pred = logits.argmax(1).numpy()
            per_class = {
                "accuracy": [float((pred[y == c] == c).mean()) for c in range(60)],
                "confusion": np.bincount(y * 60 + pred, minlength=3600).reshape(60, 60).tolist(),
            }
        log(f"{s['run']:28s} {kind:14s} {str(level):15s} top1 {row['top1']:.4f} top5 {row['top5']:.4f}")
    _write_csv(run / "robustness.csv", rows)
    (run / "per_class.json").write_text(json.dumps(per_class))
    return rows


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def merge(runs_dir, out):
    """Collect the per-run results into results/robustness.csv, per_class.json and summary.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_class, summaries = [], {}, []
    for run in sorted(p for p in Path(runs_dir).iterdir() if (p / "robustness.csv").exists()):
        with open(run / "robustness.csv") as f:
            rows += list(csv.DictReader(f))
        per_class[run.name] = json.loads((run / "per_class.json").read_text())
        summaries.append(json.loads((run / "summary.json").read_text()))
    _write_csv(out / "robustness.csv", rows)
    (out / "per_class.json").write_text(json.dumps(per_class))
    (out / "summary.json").write_text(json.dumps(summaries, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="evaluate this run folder")
    ap.add_argument("--runs", default="runs", help="with --merge: folder of evaluated runs")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--data", default="cache")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    if a.merge:
        merge(a.runs, a.out)
    else:
        evaluate_run(Path(a.run), a.data)


if __name__ == "__main__":
    main()
