"""Gradio demo: which European bird is this, and where did the model look?

Runs locally (`uv run --group app python app/app.py`, uses artifacts/ if present)
and with Grad-CAM; the public demo is the browser version in web/ (HF Gradio Spaces need PRO).
"""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import numpy as np
import timm
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms import v2 as T

from birdclf.gradcam import overlay, torch_gradcam
from birdclf.species import ENGLISH, GERMAN

MODEL_REPO = "lakhaniabhi/convnext-tiny-european-birds"
LOCAL = Path(__file__).resolve().parents[1] / "artifacts" / "convnext_tiny.safetensors"
HERE = Path(__file__).resolve().parent

PREPROCESS = T.Compose(
    [
        T.Resize(224, antialias=True),  # shorter side; training images were square crops
        T.CenterCrop(224),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


def load_model() -> torch.nn.Module:
    path = LOCAL if LOCAL.exists() else hf_hub_download(MODEL_REPO, "model.safetensors")
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(ENGLISH))
    model.load_state_dict(load_file(path))
    return model.eval()


torch.set_num_threads(max(1, os.cpu_count() or 1))
MODEL = load_model()


def classify(image: Image.Image | None):
    if image is None:
        return None, None
    image = image.convert("RGB")
    x = PREPROCESS(image)[None]
    cam, probs = torch_gradcam(MODEL, x)
    shown = np.asarray(T.CenterCrop(224)(T.Resize(224, antialias=True)(image)))
    top = np.argsort(-probs)[:5]
    labels = {f"{ENGLISH[i]} · {GERMAN[i]}": float(probs[i]) for i in top}
    return labels, overlay(shown, cam)


with gr.Blocks(title="European bird classifier") as demo:
    gr.Markdown(
        "# Which European bird is this?\n"
        "ConvNeXt-Tiny fine-tuned on **50 European species** (99.3 % test accuracy). "
        "The heatmap is **Grad-CAM**: the regions that pushed the model towards its answer. "
        "Works best when the bird fills most of the photo. "
        "[Code](https://github.com/abhisheklakhani-it/bird-species-classifier) · "
        "[Dataset](https://huggingface.co/datasets/lakhaniabhi/european-birds-50)"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Bird photo")
            btn = gr.Button("Classify", variant="primary")
        with gr.Column():
            out_label = gr.Label(num_top_classes=5, label="Top 5 (English · Deutsch)")
            out_cam = gr.Image(label="Grad-CAM: where the model looked")
    examples = sorted(str(p) for p in (HERE / "examples").glob("*.jpg"))
    gr.Examples(
        examples,
        inputs=inp,
        outputs=[out_label, out_cam],
        fn=classify,
        cache_examples=False,
        run_on_click=True,
    )
    btn.click(classify, inp, [out_label, out_cam])
    inp.upload(classify, inp, [out_label, out_cam])

if __name__ == "__main__":
    demo.launch()
