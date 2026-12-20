"""Train one model on one NTU-60 protocol.

    python -m skeleton_robustness.train --protocol xsub --model ctrgcn --aug standard --data cache --out runs

SGD with Nesterov momentum, 5 warm-up epochs and a cosine learning rate, mixed precision. The model after the
last epoch is kept; the test set is only used for reporting, never for choosing a checkpoint.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import transforms as T
from .data import load
from .models import Model


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_tensor(x):
    return torch.from_numpy(np.array(x))


@torch.no_grad()
def predict(model, x, batch=256, view=None, device="cuda"):
    """Logits for stored sequences x (CPU float16 tensor); `view(xb, i)` builds the model input of batch i."""
    model.eval()
    out = []
    for i, s in enumerate(range(0, len(x), batch)):
        xb = x[s:s + batch].to(device, non_blocking=True).float()
        xb = view(xb, i) if view else T.full(xb)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(xb).float().cpu())
    return torch.cat(out)


def topk(logits, y, k):
    return (logits.topk(k, 1).indices == torch.as_tensor(y)[:, None]).any(1).float().mean().item()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["xsub", "xview"], default="xsub")
    ap.add_argument("--model", choices=["stgcn", "ctrgcn"], default="stgcn")
    ap.add_argument("--aug", choices=["standard", "robust"], default="standard")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iters", type=int, default=0, help="stop each epoch after this many steps (timing)")
    ap.add_argument("--data", default="cache")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    name = f"{a.protocol}_{a.model}_{a.aug}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)

    xtr, ytr = load(a.protocol, "train", a.data)
    xte, yte = load(a.protocol, "test", a.data)
    xtr, xte = to_tensor(xtr), to_tensor(xte)
    ytr_t = torch.as_tensor(ytr)
    log(f"{name}: train {tuple(xtr.shape)}, test {tuple(xte.shape)}")

    model = Model(a.model).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"{a.model}: {n_params / 1e6:.2f} M parameters")
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                          lr=a.lr, momentum=0.9, nesterov=True)
    steps = len(xtr) // a.batch
    if a.max_iters:
        steps = min(steps, a.max_iters)
    total, warm = a.epochs * steps, a.warmup * steps

    def lr_at(i):
        if i < warm:
            return a.lr * (i + 1) / warm
        return 0.5 * a.lr * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm)))

    scaler = torch.amp.GradScaler()
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    history, it, t_start = [], 0, time.time()
    for epoch in range(a.epochs):
        model.train()
        t0, loss_sum, correct = time.time(), 0.0, 0
        perm = torch.randperm(len(xtr))
        for b in range(steps):
            idx = perm[b * a.batch:(b + 1) * a.batch]
            xb = xtr[idx].to(dev, non_blocking=True).float()
            yb = ytr_t[idx].to(dev, non_blocking=True)
            xb = T.augment(xb, gen, robust=a.aug == "robust")
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(xb)
                loss = F.cross_entropy(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item()
            correct += (logits.argmax(1) == yb).sum().item()
            it += 1
        rec = {"epoch": epoch + 1, "loss": loss_sum / steps, "train_acc": correct / (steps * a.batch),
               "lr": lr_at(it - 1), "seconds": time.time() - t0}
        if (epoch + 1) % 5 == 0 or epoch + 1 == a.epochs:
            logits = predict(model, xte)
            rec["test_top1"] = topk(logits, yte, 1)
        history.append(rec)
        log(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))

    logits = predict(model, xte)
    summary = {"run": name, "protocol": a.protocol, "model": a.model, "aug": a.aug, "epochs": a.epochs,
               "params": n_params, "top1": topk(logits, yte, 1), "top5": topk(logits, yte, 5),
               "train_minutes": (time.time() - t_start) / 60, "seed": a.seed}
    torch.save(model.state_dict(), out / "model.pt")
    np.save(out / "test_logits.npy", logits.numpy().astype(np.float16))
    (out / "history.json").write_text(json.dumps(history, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"done: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
