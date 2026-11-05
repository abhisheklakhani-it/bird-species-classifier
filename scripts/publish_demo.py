"""Publish the ConvNeXt weights as a HF model repo and the Gradio app as a HF Space.

The Space gets app/ plus the two modules it imports from this repo
(birdclf/gradcam.py, birdclf/species.py), so there is one copy of that code.

    uv run python scripts/publish_demo.py
"""

import json
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
MODEL_REPO = "lakhaniabhi/convnext-tiny-european-birds"
SPACE = "lakhaniabhi/european-bird-classifier"

res = json.loads((ROOT / "artifacts/torch_result.json").read_text())
t = res["test"]
MODEL_CARD = f"""---
license: mit
library_name: timm
pipeline_tag: image-classification
datasets: [lakhaniabhi/european-birds-50]
base_model: timm/convnext_tiny.fb_in22k_ft_in1k
tags: [birds, image-classification, convnext, grad-cam]
---

# ConvNeXt-Tiny for 50 European bird species

`convnext_tiny.fb_in22k_ft_in1k` (timm) fine-tuned on
[european-birds-50](https://huggingface.co/datasets/lakhaniabhi/european-birds-50).

| Test split (1,000 images, 20 per species) | |
|---|---|
| Accuracy | {t["accuracy"]:.1%} |
| Macro-F1 | {t["macro_f1"]:.3f} |
| Top-5 accuracy | {t["top5_accuracy"]:.1%} |

Trained {res["config"]["epochs"]} epochs on a {res["device"]} in {res["train_seconds"]:.0f} s
(AdamW, lr {res["config"]["lr"]:.2e} from a W&B sweep, "{res["config"]["aug"]}" augmentation,
label smoothing 0.1). Best epoch by validation accuracy: {res["best_epoch"]}.

```python
import timm
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

model = timm.create_model("convnext_tiny", num_classes=50)
model.load_state_dict(load_file(hf_hub_download("{MODEL_REPO}", "model.safetensors")))
```

Class order and names: `names_en.json` / `names_de.json` in the dataset repo.
Inputs: 224 x 224 RGB, ImageNet mean/std. Images in the dataset are tight crops,
so photos where the bird is small in the frame are harder.

Live demo: https://huggingface.co/spaces/{SPACE} ·
Code: https://github.com/abhisheklakhani-it/bird-species-classifier
"""


def main() -> None:
    api = HfApi()
    api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True, private=False)
    api.upload_file(
        path_or_fileobj=ROOT / "artifacts/convnext_tiny.safetensors",
        path_in_repo="model.safetensors",
        repo_id=MODEL_REPO,
    )
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md", repo_id=MODEL_REPO)

    api.create_repo(SPACE, repo_type="space", space_sdk="gradio", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=ROOT / "app", repo_id=SPACE, repo_type="space", ignore_patterns=["__pycache__/*", "*.pyc"]
    )
    for name in ("__init__.py", "gradcam.py", "species.py"):
        api.upload_file(
            path_or_fileobj=ROOT / "src/birdclf" / name,
            path_in_repo=f"birdclf/{name}",
            repo_id=SPACE,
            repo_type="space",
        )
    print(f"model: https://huggingface.co/{MODEL_REPO}\nspace: https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
