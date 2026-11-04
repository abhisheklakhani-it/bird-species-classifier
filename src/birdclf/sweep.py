"""W&B sweep over learning rate and augmentation strength for ConvNeXt-Tiny.

Bayesian search, short 5-epoch trials, scored on validation accuracy only.
The best trial's lr/aug go to artifacts/sweep_best.json for the final run.

    python -m birdclf.sweep --count 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import wandb

from birdclf.train_torch import DEFAULTS, run

PROJECT = "bird-species-classifier"
SWEEP = {
    "name": "convnext-lr-aug",
    "method": "bayes",
    "metric": {"name": "best_val/accuracy", "goal": "maximize"},
    "parameters": {
        "lr": {"distribution": "log_uniform_values", "min": 3e-5, "max": 1e-3},
        "aug": {"values": ["light", "medium", "strong"]},
    },
}
TRIAL_EPOCHS = 5


def trial() -> None:
    run(
        {**DEFAULTS, "epochs": TRIAL_EPOCHS},
        smoke=False,
        sweep=True,
        out=Path("artifacts/sweep_tmp"),
        use_wandb=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=8)
    a = p.parse_args()
    sweep_id = wandb.sweep(SWEEP, project=PROJECT)
    wandb.agent(sweep_id, function=trial, count=a.count)

    api = wandb.Api()
    sweep = api.sweep(f"{api.default_entity}/{PROJECT}/{sweep_id}")
    runs = sorted(sweep.runs, key=lambda r: r.summary.get("best_val/accuracy", 0), reverse=True)
    table = [
        {
            "lr": r.config["lr"],
            "aug": r.config["aug"],
            "val_accuracy": r.summary.get("best_val/accuracy"),
            "url": r.url,
        }
        for r in runs
    ]
    best = {
        "sweep_id": sweep_id,
        "sweep_url": sweep.url,
        "lr": table[0]["lr"],
        "aug": table[0]["aug"],
        "trials": table,
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/sweep_best.json").write_text(json.dumps(best, indent=2))
    print(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
