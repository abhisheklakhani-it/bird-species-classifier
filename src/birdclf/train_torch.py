"""PyTorch: fine-tune ConvNeXt-Tiny (timm, ImageNet-22k pretrained) and log to W&B.

    python -m birdclf.train_torch                       # final run, scores test once
    python -m birdclf.train_torch --sweep               # one sweep trial: val only
    python -m birdclf.train_torch --smoke               # CPU check, 64 images, no W&B

Sweep trials never look at the test split; only the final run does.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from birdclf import data
from birdclf.metrics import summarize, top_confusions
from birdclf.species import ENGLISH

MODEL = "convnext_tiny.fb_in22k_ft_in1k"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEFAULTS = {
    "lr": 2e-4,
    "aug": "medium",
    "epochs": 10,
    "batch_size": 64,
    "weight_decay": 0.05,
    "label_smoothing": 0.1,
    "seed": 42,
}


def train_transform(aug: str) -> T.Compose:
    scale = {"light": 0.8, "medium": 0.6, "strong": 0.35}[aug]
    ops = [T.RandomResizedCrop(224, scale=(scale, 1.0), antialias=True), T.RandomHorizontalFlip()]
    if aug == "medium":
        ops.append(T.ColorJitter(0.2, 0.2, 0.2))
    if aug == "strong":
        ops.append(T.TrivialAugmentWide())
    ops += [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
    if aug == "strong":
        ops.append(T.RandomErasing(p=0.25))
    return T.Compose(ops)


def eval_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize((224, 224), antialias=True),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(MEAN, STD),
        ]
    )


class Birds(Dataset):
    def __init__(self, split: data.Split, transform: T.Compose):
        self.split, self.transform = split, transform

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, i: int):
        im = Image.open(io.BytesIO(self.split.images[i])).convert("RGB")
        return self.transform(im), int(self.split.labels[i])


def build_model(pretrained: bool = True) -> nn.Module:
    return timm.create_model(MODEL, pretrained=pretrained, num_classes=len(ENGLISH))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(x.to(device, memory_format=torch.channels_last)).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def run(cfg: dict, smoke: bool, sweep: bool, out: Path, use_wandb: bool) -> dict:
    wb = None
    if use_wandb:  # first, so a sweep's lr/aug override the defaults before anything is built
        import wandb

        wb = wandb.init(
            project="bird-species-classifier",
            config=cfg,
            job_type="sweep" if sweep else "train",
            tags=["pytorch", "convnext-tiny"],
        )
        cfg = {**cfg, **dict(wb.config)}
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits = data.load()
    if smoke:
        splits = {k: v.head(64) for k, v in splits.items()}
    workers = 0 if smoke else min(4, os.cpu_count() or 1)
    train_dl = DataLoader(
        Birds(splits["train"], train_transform(cfg["aug"])),
        cfg["batch_size"],
        shuffle=True,
        num_workers=workers,
        drop_last=not smoke,
        pin_memory=True,
    )

    def eval_dl(s):
        return DataLoader(Birds(splits[s], eval_transform()), 128, num_workers=workers)

    model = build_model(pretrained=not smoke).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(train_dl)
    warmup = len(train_dl)  # one epoch of linear warmup, then cosine to 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / warmup
            if s < warmup
            else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
        ),
    )
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    best_acc, best_epoch, t0 = -1.0, 0, time.time()
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device, memory_format=torch.channels_last), y.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item() * len(y), n + len(y)
        val = summarize(predict(model, eval_dl("validation"), device), splits["validation"].labels)
        print(f"epoch {epoch}: train_loss {total / n:.3f}  val_acc {val['accuracy']:.4f}")
        if wb:
            wb.log(
                {
                    "epoch": epoch,
                    "train/loss": total / n,
                    "lr": sched.get_last_lr()[0],
                    **{f"val/{k}": v for k, v in val.items()},
                }
            )
        if val["accuracy"] > best_acc:
            best_acc, best_epoch = val["accuracy"], epoch
            torch.save(model.state_dict(), out / "convnext_tiny.pt")
    train_seconds = time.time() - t0

    model.load_state_dict(torch.load(out / "convnext_tiny.pt", map_location=device))
    result = {
        "framework": "pytorch",
        "model": MODEL,
        "config": cfg,
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 1),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "validation": summarize(predict(model, eval_dl("validation"), device), splits["validation"].labels),
    }
    if not sweep:
        probs = predict(model, eval_dl("test"), device)
        result["test"] = summarize(probs, splits["test"].labels)
        result["test_confusions"] = top_confusions(probs.argmax(1), splits["test"].labels, ENGLISH)
        np.save(out / "torch_test_probs.npy", probs)
        (out / "torch_result.json").write_text(json.dumps(result, indent=2))
    if wb:
        wb.summary.update(
            {
                "best_epoch": best_epoch,
                "train_seconds": result["train_seconds"],
                **{f"best_val/{k}": v for k, v in result["validation"].items()},
                **{f"test/{k}": v for k, v in result.get("test", {}).items()},
            }
        )
        wb.finish()
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=1))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--sweep", action="store_true", help="sweep trial: W&B config, val only")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = p.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    if a.smoke:
        cfg.update(epochs=1, batch_size=16)
    run(cfg, a.smoke, a.sweep, a.out, use_wandb=not (a.smoke or a.no_wandb))


if __name__ == "__main__":
    main()
