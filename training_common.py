import random
from pathlib import Path
import json

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from config import cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def save_torch(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def collate(items):
    return ([s["text"] for s in items], [s["image_path"] for s in items],
            [s["semantic_struct"] for s in items], torch.tensor([s["label"] for s in items]),
            torch.tensor([s["route_label"] for s in items]))


def train_epoch(model, loader, optimizer, weights, device):
    model.train()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for texts, paths, fields, labels, routes in loader:
        labels, routes = labels.to(device), routes.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, extra = model(texts, paths, fields)
        ce = F.cross_entropy(logits, labels, reduction="none")
        if cfg.task == "task2":
            ce = weights[labels] * ce * (0.8 + 0.2 * (1 - (-ce).exp()).square())
        main = ce.mean()
        router = F.cross_entropy(extra["route_logits"], routes)
        loss = main + cfg.router_loss_weight * router if cfg.router_loss_weight else main
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        totals[:2] += torch.stack([main, router]).detach() * len(labels)
        totals[2] += len(labels)
    if dist.is_initialized():
        dist.all_reduce(totals)
    return (totals[:2] / totals[2]).tolist()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def metrics(y, pred, classes):
    cm = np.zeros((classes, classes), dtype=int)
    np.add.at(cm, (y, pred), 1)
    tp = cm.diagonal()
    support = cm.sum(1)
    p = tp / np.maximum(cm.sum(0), 1)
    r = tp / np.maximum(support, 1)
    f = 2 * tp / np.maximum(support + cm.sum(0), 1)
    return dict(n=int(cm.sum()), accuracy=float(tp.sum() / cm.sum()),
                macro_p=float(p.mean()), macro_r=float(r.mean()), macro_f1=float(f.mean()),
                per_class=[dict(id=i, support=int(support[i]), precision=float(p[i]), recall=float(r[i]), f1=float(f[i]))
                           for i in range(classes)], confusion_matrix=cm.tolist())
