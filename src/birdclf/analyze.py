"""Local analysis of the Colab results (run on the Mac after unzipping bird_results.zip).

- McNemar's exact test: is ConvNeXt's lead on the same 1,000 test images real?
- 95 % confidence intervals for both accuracies.
- A fair CPU latency comparison on this machine, batch 1: Keras eager vs
  tf.function, PyTorch eager vs ONNX Runtime (the Colab number in
  comparison.json is eager-mode only, which is slow for Keras).
- The hardest-species chart, redrawn with a zoomed axis.

    uv run --extra keras --with onnxruntime --with onnx --with onnxscript python -m birdclf.analyze
"""

from __future__ import annotations

import io
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

from birdclf import data
from birdclf.metrics import mcnemar_exact
from birdclf.species import ENGLISH

ART = Path("artifacts")
RESULTS = Path("results")
FIG = Path("docs")


def median_ms(fn, n: int = 40) -> float:
    for _ in range(5):
        fn()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        fn()
        t.append(time.perf_counter() - s)
    return round(1000 * float(np.median(t)), 1)


def plot_hardest(probs: dict[str, np.ndarray], labels: np.ndarray, path: Path, k: int = 15) -> None:
    import matplotlib.pyplot as plt

    acc = {
        m: np.array([(p.argmax(1)[labels == c] == c).mean() for c in range(len(ENGLISH))])
        for m, p in probs.items()
    }
    order = np.lexsort((np.maximum(acc["keras"], acc["torch"]), np.minimum(acc["keras"], acc["torch"])))[:k]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(order))
    ax.barh(y - 0.2, acc["keras"][order], 0.4, label="Keras EfficientNetV2-B0", color="#E8710A")
    ax.barh(y + 0.2, acc["torch"][order], 0.4, label="PyTorch ConvNeXt-Tiny", color="#3B6FD8")
    ax.set_yticks(y, [ENGLISH[i] for i in order])
    ax.invert_yaxis()
    ax.set_xlim(0.7, 1.0)
    ax.set_xlabel("test accuracy (20 images per species; axis starts at 0.7)")
    ax.set_title(f"The {k} hardest species for either model")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    import keras
    import onnxruntime as ort
    import tensorflow as tf
    import torch
    from PIL import Image

    from birdclf.train_torch import build_model, eval_transform

    test = data.load()["test"]
    y = test.labels
    probs = {k: np.load(ART / f"{k}_test_probs.npy") for k in ("keras", "torch")}
    kp, tp = probs["keras"].argmax(1), probs["torch"].argmax(1)
    test_stats = mcnemar_exact(kp == y, tp == y)
    ci = {
        k: round(1.96 * math.sqrt(a * (1 - a) / len(y)), 4)
        for k, a in (("keras", float((kp == y).mean())), ("torch", float((tp == y).mean())))
    }

    km = keras.models.load_model(ART / "efficientnetv2_b0.keras")
    tm = build_model(pretrained=False)
    tm.load_state_dict(torch.load(ART / "convnext_tiny.pt", map_location="cpu"))
    tm.eval()
    img = np.asarray(Image.open(io.BytesIO(test.images[0])).convert("RGB"))
    xk = tf.constant(img[None].astype("float32"))
    xt = eval_transform()(Image.fromarray(img))[None]
    onnx_path = ART / "convnext_tiny.onnx"
    torch.onnx.export(tm, (xt,), onnx_path, input_names=["image"], output_names=["logits"], dynamo=True)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        onnx_diff = float(np.abs(sess.run(None, {"image": xt.numpy()})[0] - tm(xt).numpy()).max())
    k_graph = tf.function(lambda a: km(a, training=False))
    with torch.no_grad():
        latency = {
            "keras_eager_ms": median_ms(lambda: km(xk, training=False)),
            "keras_tf_function_ms": median_ms(lambda: k_graph(xk)),
            "torch_eager_ms": median_ms(lambda: tm(xt)),
            "convnext_onnxruntime_ms": median_ms(lambda: sess.run(None, {"image": xt.numpy()})),
        }
    out = {
        "mcnemar": test_stats,
        "accuracy_95ci_halfwidth": ci,
        "latency_batch1_cpu": {
            **latency,
            "machine": f"{platform.machine()} {platform.system()}",
            "torch_has_onednn": torch.backends.mkldnn.is_available(),
            "onnx_max_abs_diff_vs_torch": onnx_diff,
        },
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "analysis.json").write_text(json.dumps(out, indent=2))
    plot_hardest(probs, y, FIG / "hardest_species.png")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
