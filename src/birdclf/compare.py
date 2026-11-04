"""Compare the two final models: test metrics, training time, size, CPU latency,
per-class accuracy, and a Grad-CAM figure for 6 test images.

Run after both trainers (needs artifacts/ from them):

    python -m birdclf.compare
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from birdclf import data, gradcam
from birdclf.species import ENGLISH

ART = Path("artifacts")
RESULTS = Path("results")
FIG = Path("docs")


def cpu_latency_ms(fn, n: int = 30) -> float:
    for _ in range(3):
        fn()
    times = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return round(1000 * float(np.median(times)), 1)


def pick_examples(labels: np.ndarray, kp: np.ndarray, tp: np.ndarray, seed: int = 0) -> list[int]:
    """3 images both models get right and 3 that at least one model gets wrong."""
    rng = np.random.default_rng(seed)
    right = rng.permutation(np.flatnonzero((kp == labels) & (tp == labels))).tolist()
    wrong = rng.permutation(np.flatnonzero((kp != labels) | (tp != labels))).tolist()
    picked = wrong[:3] + right[: 6 - min(3, len(wrong))]
    return picked + wrong[3 : 3 + 6 - len(picked)]  # top up if one group is short


def main(smoke: bool = False) -> None:
    import keras
    import matplotlib.pyplot as plt
    import tensorflow as tf
    import torch

    from birdclf.train_torch import build_model, eval_transform

    test = data.load()["test"]
    if smoke:  # matches the 64 test images of a --smoke training run
        test = test.head(64)
    res = {k: json.loads((ART / f"{k}_result.json").read_text()) for k in ("keras", "torch")}
    probs = {k: np.load(ART / f"{k}_test_probs.npy") for k in ("keras", "torch")}

    km = keras.models.load_model(ART / "efficientnetv2_b0.keras")
    tm = build_model(pretrained=False)
    tm.load_state_dict(torch.load(ART / "convnext_tiny.pt", map_location="cpu"))
    tm.eval()
    img0 = np.asarray(Image.open(io.BytesIO(test.images[0])).convert("RGB"))
    x0 = eval_transform()(Image.fromarray(img0))[None]
    torch.set_num_threads(2)
    with tf.device("/CPU:0"):
        k_lat = cpu_latency_ms(lambda: km(img0[None].astype("float32"), training=False))
    with torch.no_grad():
        t_lat = cpu_latency_ms(lambda: tm(x0))

    rows = []
    for k, lat, f in (("keras", k_lat, "efficientnetv2_b0.keras"), ("torch", t_lat, "convnext_tiny.pt")):
        r = res[k]
        rows.append(
            {
                "framework": r["framework"],
                "model": r["model"],
                "params_m": r["params_m"],
                "file_mb": round((ART / f).stat().st_size / 2**20, 1),
                "train_seconds": r["train_seconds"],
                "device": r["device"],
                "best_epoch": r["best_epoch"],
                "cpu_latency_ms": lat,
                **{f"val_{m}": v for m, v in r["validation"].items()},
                **{f"test_{m}": v for m, v in r["test"].items()},
                "test_confusions": r["test_confusions"],
            }
        )
    both_wrong = int(
        ((probs["keras"].argmax(1) != test.labels) & (probs["torch"].argmax(1) != test.labels)).sum()
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "comparison.json").write_text(json.dumps({"models": rows, "both_wrong": both_wrong}, indent=2))

    # Per-class test accuracy, sorted by the weaker model.
    FIG.mkdir(exist_ok=True)
    acc = {
        k: np.array([(probs[k].argmax(1)[test.labels == c] == c).mean() for c in range(len(ENGLISH))])
        for k in probs
    }
    order = np.argsort(np.minimum(acc["keras"], acc["torch"]))[:15]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(order))
    ax.barh(y - 0.2, acc["keras"][order], 0.4, label="Keras EfficientNetV2-B0", color="#E8710A")
    ax.barh(y + 0.2, acc["torch"][order], 0.4, label="PyTorch ConvNeXt-Tiny", color="#3B6FD8")
    ax.set_yticks(y, [ENGLISH[i] for i in order])
    ax.invert_yaxis()
    ax.set_xlabel("test accuracy (20 images per species)")
    ax.set_title("The 15 hardest species")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "hardest_species.png", dpi=150)

    # Grad-CAM grid: image | Keras | ConvNeXt.
    kp, tp = probs["keras"].argmax(1), probs["torch"].argmax(1)
    idx = pick_examples(test.labels, kp, tp)
    fig, axes = plt.subplots(len(idx), 3, figsize=(7.5, 2.6 * len(idx)))
    for row, i in enumerate(idx):
        img = np.asarray(Image.open(io.BytesIO(test.images[i])).convert("RGB"))
        kcam, _ = gradcam.keras_gradcam(km, img)
        tcam, _ = gradcam.torch_gradcam(tm, eval_transform()(Image.fromarray(img))[None])
        panels = [
            (img, f"true: {ENGLISH[test.labels[i]]}"),
            (gradcam.overlay(img, kcam), f"Keras: {ENGLISH[kp[i]]}"),
            (gradcam.overlay(img, tcam), f"ConvNeXt: {ENGLISH[tp[i]]}"),
        ]
        for col, (im, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(im)
            wrong = col > 0 and title.split(": ")[1] != ENGLISH[test.labels[i]]
            ax.set_title(title, fontsize=9, color="#C62828" if wrong else "black")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "gradcam.png", dpi=120)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    import sys

    main(smoke="--smoke" in sys.argv)
