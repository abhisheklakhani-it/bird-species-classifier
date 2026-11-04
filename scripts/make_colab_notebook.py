"""Build notebooks/train_colab.ipynb from the project's own source files.

The notebook writes src/birdclf/*.py into the Colab machine unchanged, so Colab
trains with exactly the code in this repo. It uses Colab's preinstalled
TensorFlow/Keras and PyTorch (they match its CUDA) and pins the rest to uv.lock.

    uv run python scripts/make_colab_notebook.py
"""

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "__init__.py",
    "species.py",
    "data.py",
    "metrics.py",
    "gradcam.py",
    "train_keras.py",
    "train_torch.py",
    "sweep.py",
    "compare.py",
]


def locked(name: str) -> str:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    return next(p["version"] for p in lock["package"] if p["name"] == name)


PINS = " ".join(f"{n}=={locked(n)}" for n in ("timm", "wandb", "datasets"))


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip().splitlines(keepends=True),
    }


def write_file(name: str) -> dict:
    return code(f"%%writefile src/birdclf/{name}\n" + (ROOT / "src/birdclf" / name).read_text())


cells = [
    md("""
# Train both bird classifiers (Colab, free T4 GPU)

Part of [bird-species-classifier](https://github.com/abhisheklakhani-it/bird-species-classifier).
Data: [lakhaniabhi/european-birds-50](https://huggingface.co/datasets/lakhaniabhi/european-birds-50).

1. **Runtime → Change runtime type → T4 GPU.**
2. Add your W&B key: click the **key icon (Secrets)** on the left, add `WANDB_API_KEY`, and switch on *Notebook access*.
3. **Runtime → Run all.** About 45 minutes: Keras run (~8 min), sweep of 8 PyTorch trials (~25 min), final PyTorch run (~6 min), comparison.
4. The last cell downloads `bird_results.zip` (~180 MB). Give it to Claude.
"""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    code(f"!pip -q install {PINS}"),
    code("""
import os, sys
os.makedirs("src/birdclf", exist_ok=True)
sys.path.insert(0, "src")
os.environ["PYTHONPATH"] = "src"
from google.colab import userdata
os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
import tensorflow as tf, keras, torch, timm, wandb
print("TF", tf.__version__, "| Keras", keras.__version__, "| torch", torch.__version__,
      "| timm", timm.__version__, "| wandb", wandb.__version__)
"""),
    *[write_file(f) for f in FILES],
    md("Smoke checks: both trainers on 64 images for 1-2 epochs, no W&B (about 2 minutes)."),
    code(
        "!python -m birdclf.train_keras --smoke --out smoke 2>&1 | tail -3\n"
        "!python -m birdclf.train_torch --smoke --out smoke 2>&1 | tail -3"
    ),
    md("**Keras EfficientNetV2-B0**: 2 epochs head only, then 8 epochs full fine-tune. Scores test once."),
    code("!python -m birdclf.train_keras"),
    md(
        "**W&B sweep** for ConvNeXt-Tiny: 8 Bayesian trials over learning rate and augmentation, 5 epochs each, validation only."
    ),
    code("!python -m birdclf.sweep --count 8"),
    md(
        "**Final PyTorch ConvNeXt-Tiny** run with the sweep's best lr and augmentation, 10 epochs, test scored once."
    ),
    code("""
import json, subprocess
best = json.load(open("artifacts/sweep_best.json"))
print("best from sweep:", best["lr"], best["aug"])
subprocess.run([sys.executable, "-m", "birdclf.train_torch", "--lr", str(best["lr"]), "--aug", best["aug"]], check=True)
"""),
    md(
        "Compare: metrics, CPU latency (same Colab CPU for both), hardest species, Grad-CAM for 6 test images."
    ),
    code("!python -m birdclf.compare"),
    code("""
from IPython.display import Image as Show, display
display(Show("docs/gradcam.png", width=600)); display(Show("docs/hardest_species.png", width=600))
"""),
    code("""
!rm -rf artifacts/sweep_tmp
!zip -qr bird_results.zip artifacts results docs
from google.colab import files
files.download("bird_results.zip")
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = ROOT / "notebooks" / "train_colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {out.relative_to(ROOT)} ({len(cells)} cells, pins: {PINS})")
