"""Train the CLS-based SGR-Meme model for one task and seed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch.utils.data import DataLoader

from config import cfg
from dataset import MemeDataset
import meme
from training_common import atomic_json, collate, metrics, save_torch, seed_all, train_epoch


@torch.inference_mode()
def evaluate(model, loader, device, output, split):
    model.eval()
    predictions, labels = [], []
    pending = output / f"{split}_predictions.jsonl.tmp"
    with pending.open("w", encoding="utf-8") as stream:
        for texts, paths, fields, y, route_targets in loader:
            logits, extra = model(texts, paths, fields, diagnostics=True)
            guesses = logits.argmax(-1).tolist()
            labels.extend(y.tolist())
            predictions.extend(guesses)
            for j, path in enumerate(paths):
                row = dict(id=os.path.relpath(path, cfg.image_root), label=int(y[j]), prediction=guesses[j],
                           correct=guesses[j] == int(y[j]), logits=logits[j].tolist(),
                           route_target=int(route_targets[j]), route_used=int(extra["route_used"][j]),
                           route_logits=extra["route_logits"][j].tolist(),
                           candidate_logits=extra["candidate_logits"][j].tolist(),
                           field_attention=extra["field_attention"][j].tolist())
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(output / f"{split}_predictions.jsonl")
    report = metrics(labels, predictions, cfg.num_classes)
    atomic_json(output / f"{split}_metrics.json", report)
    return report


def train_one(task, train, evaluation, split, root, batch, device, epochs=20, seed=42):
    seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg.task, cfg.device, cfg.routing_variant = task, str(device), "learned"
    cfg.router_loss_weight, cfg.gat_heads, cfg.freeze_clip = 0.1, 4, False
    output = root / "cls"
    output.mkdir()
    counts = torch.bincount(torch.tensor([train[i]["label"] for i in range(len(train))]), minlength=cfg.num_classes)
    weights = (len(train) / (cfg.num_classes * counts.clamp_min(1))).to(device)
    train_loader = DataLoader(train, batch_size=batch, shuffle=True, collate_fn=collate)
    eval_loader = DataLoader(evaluation, batch_size=batch, shuffle=False, collate_fn=collate)
    model = meme.SGRMeme(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    settings = dict(task=task, variant="cls", seed=seed, epochs=epochs, batch_size=batch,
                    lr=2e-5, weight_decay=1e-4, optimizer="AdamW", scheduler="CosineAnnealingLR",
                    router_loss_weight=cfg.router_loss_weight, split=split, train_n=len(train),
                    eval_n=len(evaluation), clip_path=str(cfg.clip_path), gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                    model_sha256=hashlib.sha256(Path(meme.__file__).read_bytes()).hexdigest())
    atomic_json(output / "settings.json", settings)
    print(json.dumps(settings), flush=True)
    history = []
    for epoch in range(1, epochs + 1):
        main, route = train_epoch(model, train_loader, optimizer, weights, device)
        history.append(dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], main_loss=main, route_loss=route))
        scheduler.step()
        atomic_json(output / "history.json", history)
        print(f"cls epoch={epoch}/{epochs} train_loss={main + cfg.router_loss_weight * route:.5f}", flush=True)
    save_torch(output / "final.pt", model.state_dict())
    report = evaluate(model, eval_loader, device, output, split)
    print(f"cls {split} Macro-F1={report['macro_f1']:.5f}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("task1", "task2"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=("validation", "official"), default="official")
    p.add_argument("--batch-size", type=int, default=os.getenv("BATCH_SIZE", "16"))
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("Batch size must be positive")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        p.error("Expected exactly one visible CUDA GPU")
    cfg.clip_path = os.getenv("CLIP_PATH", cfg.clip_path)
    train_path, eval_path = Path(cfg.train_json), Path(cfg.test_json)
    if args.split == "validation":
        directory = train_path.parent / "split_90_10_seed42"
        train_path, eval_path = directory / "train_struct.json", directory / "val_struct.json"
    train = MemeDataset(str(train_path), cfg.image_root, args.task)
    evaluation = MemeDataset(str(eval_path), cfg.image_root, args.task)
    parent = Path("runs_sgr_meme")
    parent.mkdir(exist_ok=True)
    root = Path(mkdtemp(prefix=f"{args.task}_{args.split}_seed{args.seed}_", dir=parent)).resolve()
    print(f"GPU={os.getenv('CUDA_VISIBLE_DEVICES')} | {torch.cuda.get_device_name(0)} | results={root}", flush=True)
    report = train_one(args.task, train, evaluation, args.split, root,
                       args.batch_size, torch.device("cuda:0"), seed=args.seed)
    atomic_json(root / "summary.json", {"cls": report})


if __name__ == "__main__":
    main()
