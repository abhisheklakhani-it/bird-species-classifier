"""Export ConvNeXt-Tiny for the browser demo (onnxruntime-web) and check it.

Writes
  artifacts/web/model.onnx        float32, one file (no external .data)
  artifacts/web/model_int8.onnx   dynamic int8 quantization of the Linear (MatMul) layers only
  web/labels.json                 English + German names in class order
  web/reference.json              top-5 per example photo, to compare with the browser
  results/web_model.json          size and test accuracy of both files vs PyTorch

    uv run --with onnx --with onnxruntime --with onnxscript python scripts/export_web_model.py
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms import v2 as T

from birdclf import data
from birdclf.species import ENGLISH, GERMAN

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "web"
WEB = ROOT / "web"

# Same preprocessing as app/app.py and the training eval transform.
PREPROCESS = T.Compose(
    [
        T.Resize(224, antialias=True),
        T.CenterCrop(224),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def run(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    return softmax(sess.run(None, {"image": x})[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = timm.create_model("convnext_tiny", pretrained=False, num_classes=len(ENGLISH))
    model.load_state_dict(load_file(ROOT / "artifacts" / "convnext_tiny.safetensors"))
    model.eval()

    fp32, int8 = OUT / "model.onnx", OUT / "model_int8.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, 224, 224),),
        fp32,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # the legacy exporter writes one self-contained file
    )
    # Only MatMul/Gemm: onnxruntime-web (wasm) has no ConvInteger kernel. ConvNeXt keeps most
    # of its weights in the Linear layers of each block anyway.
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])

    sessions = {p.name: ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for p in (fp32, int8)}

    test = data.load("local")["test"]
    x = torch.stack([PREPROCESS(Image.open(io.BytesIO(b)).convert("RGB")) for b in test.images])
    with torch.no_grad():
        ref = torch.cat([model(x[i : i + 50]) for i in range(0, len(x), 50)]).softmax(-1).numpy()
    y = test.labels
    report = {"test_images": len(y), "pytorch_accuracy": float((ref.argmax(1) == y).mean())}
    for name, sess in sessions.items():
        p = np.concatenate([run(sess, x[i : i + 50].numpy()) for i in range(0, len(x), 50)])
        x1 = x[:1].numpy()
        run(sess, x1)
        t0 = time.perf_counter()
        for _ in range(20):
            run(sess, x1)
        report[name] = {
            "size_mb": round((OUT / name).stat().st_size / 1e6, 1),
            "test_accuracy": float((p.argmax(1) == y).mean()),
            "same_top1_as_pytorch": float((p.argmax(1) == ref.argmax(1)).mean()),
            "max_abs_prob_diff_vs_pytorch": float(np.abs(p - ref).max()),
            "cpu_ms_batch1_python": round((time.perf_counter() - t0) / 20 * 1000, 1),
        }

    WEB.mkdir(exist_ok=True)
    (WEB / "labels.json").write_text(json.dumps({"en": ENGLISH, "de": GERMAN}, ensure_ascii=False, indent=0))
    examples = {}
    for path in sorted((WEB / "examples").glob("*.jpg")):
        xe = PREPROCESS(Image.open(path).convert("RGB"))[None].numpy()
        p = run(sessions[int8.name], xe)[0]
        top = np.argsort(-p)[:5]
        examples[path.stem] = [[ENGLISH[i], round(float(p[i]), 4)] for i in top]
    (WEB / "reference.json").write_text(json.dumps(examples, indent=1))

    (ROOT / "results" / "web_model.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
