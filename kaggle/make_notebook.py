"""Build a Kaggle notebook that writes the package and runs a list of shell commands.

    python kaggle/make_notebook.py --stage smoke --out build/
    python kaggle/make_notebook.py --stage full --epochs 30 --out build/full
    python kaggle/make_notebook.py --stage demo --out build/demo    # after the full run

Kaggle settings: GPU T4 x2, dataset jarex616/ntu-rgb-d-60-skeleton-data-npz attached.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "skeleton_robustness"
DATASET = "jarex616/ntu-rgb-d-60-skeleton-data-npz"
WORK = "/kaggle/working"
CACHE = "/tmp/cache"


def job(protocol, model, aug, epochs, gpu, extra=""):
    """Train one model, then evaluate it under all corruptions on the same GPU."""
    name = f"{protocol}_{model}_{aug}"
    env = f"CUDA_VISIBLE_DEVICES={gpu}"
    return (f"{env} python -m skeleton_robustness.train --protocol {protocol} --model {model} --aug {aug} "
            f"--epochs {epochs} --data {CACHE} --out {WORK}/runs {extra} >> {WORK}/logs/{name}.log 2>&1 ; "
            f"{env} python -m skeleton_robustness.evaluate --run {WORK}/runs/{name} --data {CACHE} "
            f">> {WORK}/logs/{name}.log 2>&1")


def streams(*jobs_per_gpu):
    """One sequence of jobs per GPU, all GPUs at the same time; waits for all of them."""
    return " & ".join(f"( {' ; '.join(jobs)} )" for jobs in jobs_per_gpu) + " ; wait"


PREPARE = (f"python -c \"from skeleton_robustness.data import prepare; prepare('xsub', '{CACHE}'); "
           f"prepare('xview', '{CACHE}')\"")
FINISH = [
    f"tail -n 3 {WORK}/logs/*.log",
    f"python -m skeleton_robustness.evaluate --merge --runs {WORK}/runs --out {WORK}/results",
    f"python -m skeleton_robustness.plots --skeleton --data {CACHE} --figures {WORK}/results",
]

STAGES = {
    "smoke": [
        "nvidia-smi --query-gpu=name,memory.total --format=csv",
        f"python -c \"from skeleton_robustness.data import prepare; prepare('xsub', '{CACHE}')\"",
        streams([job("xsub", "stgcn", "standard", 1, 0, "--max-iters 150")],
                [job("xsub", "ctrgcn", "robust", 1, 1, "--max-iters 150")]),
    ] + FINISH,
}


TRAIN_SLUG = "skeleton-action-recognition-robustness"
# The demo notebook runs on CPU with the training notebook's output attached as an input.
DEMO = [f"python -m skeleton_robustness.demo --runs /kaggle/input --out {WORK}/demo"]


def full_stage(epochs):
    """Six runs on two GPUs, balanced so both streams take about the same time (CTR-GCN is ~2x slower)."""
    gpu0 = [job("xsub", "stgcn", "standard", epochs, 0), job("xsub", "stgcn", "robust", epochs, 0),
            job("xview", "stgcn", "standard", epochs, 0), job("xview", "ctrgcn", "standard", epochs, 0)]
    gpu1 = [job("xsub", "ctrgcn", "standard", epochs, 1), job("xsub", "ctrgcn", "robust", epochs, 1)]
    return ["nvidia-smi --query-gpu=name,memory.total --format=csv", PREPARE, streams(gpu0, gpu1)] + FINISH


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def build(commands, title, outputs=("results", "runs", "logs"), settings=f"GPU T4 x2, dataset `{DATASET}`"):
    cells = [cell(f"# {title}\n\nSettings: {settings}.", "markdown"),
             cell(f"!mkdir -p {WORK}/skeleton_robustness {WORK}/logs {CACHE}")]
    for f in sorted(PKG.glob("*.py")):
        cells.append(cell(f"%%writefile {WORK}/skeleton_robustness/{f.name}\n" + f.read_text(encoding="utf-8")))
    for c in commands:
        cells.append(cell(f"!cd {WORK} && {c}"))
    cells.append(cell(f"!cd {WORK} && cp logs/*.log runs/ 2>/dev/null;zip -qr outputs.zip {' '.join(outputs)} "
                      f"&& ls -la"))
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--slug", default=TRAIN_SLUG)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    demo = a.stage == "demo"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nb = out / "notebook.ipynb"
    if demo:
        notebook = build(DEMO, "Skeleton action recognition robustness (demo predictions)", outputs=("demo",),
                         settings=f"CPU, dataset `{DATASET}`, output of `busraa6/{TRAIN_SLUG}`")
    else:
        cmds = STAGES[a.stage] if a.stage in STAGES else full_stage(a.epochs)
        notebook = build(cmds, f"Skeleton action recognition robustness ({a.stage})")
    nb.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    slug = a.slug if not demo else "skeleton-action-recognition-demo"
    meta = {"id": f"busraa6/{slug}", "title": slug, "code_file": nb.name, "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": not demo, "enable_internet": True,
            "dataset_sources": [DATASET], "competition_sources": [],
            "kernel_sources": [f"busraa6/{TRAIN_SLUG}"] if demo else []}
    if not demo:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {nb}")


if __name__ == "__main__":
    main()
