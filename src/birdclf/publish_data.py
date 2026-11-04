"""Push data/split to the Hugging Face Hub so Colab and the demo can load it.

uv run python -m birdclf.publish_data
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, Features, Image
from huggingface_hub import HfApi

from birdclf.species import CLASSES, ENGLISH, GERMAN

REPO = "lakhaniabhi/european-birds-50"
SPLIT = Path("data/split")

CARD = """---
license: cc0-1.0
task_categories: [image-classification]
size_categories: [1K<n<10K]
pretty_name: European Birds 50
---

# European Birds 50

50 bird species that live in Europe (most of them in Germany), taken from the
CC0 [BIRDS 525 species](https://www.kaggle.com/datasets/gpiosenka/100-bird-species)
dataset by Gerald Piosenka, via the
[`yashikota/birds-525-species-image-classification`](https://huggingface.co/datasets/yashikota/birds-525-species-image-classification) copy.

**Re-split without leakage.** The original split has 5 validation and 5 test
images per species, and some test images are near-copies of training images.
All {total} images were pooled, near-duplicates (64-bit difference hash, at most
4 bits apart; {groups} groups) were kept in the same split, and each species got
20 validation and 20 test images.

| Split | Images |
|---|---|
| train | {train} |
| validation | {validation} |
| test | {test} |

Images are 224 x 224 RGB, mostly cropped so the bird fills the frame.
Labels have English and German names in `names_en.json` / `names_de.json`.
Built by [bird-species-classifier](https://github.com/abhisheklakhani-it/bird-species-classifier).
"""


def main() -> None:
    features = Features({"image": Image(), "label": ClassLabel(names=[c.title() for c in CLASSES])})
    dd = DatasetDict(
        {
            name: Dataset.from_parquet(str(SPLIT / f"{name}.parquet")).cast(features)
            for name in ("train", "validation", "test")
        }
    )
    dd.push_to_hub(REPO, private=False)
    s = json.loads((SPLIT / "summary.json").read_text())
    api = HfApi()
    card = CARD.format(
        total=s["train"] + s["validation"] + s["test"],
        groups=s["near_duplicate_groups"],
        **{k: s[k] for k in ("train", "validation", "test")},
    )
    api.upload_file(
        path_or_fileobj=card.encode(),
        path_in_repo="README.md",
        repo_id=REPO,
        repo_type="dataset",
    )
    for fname, names in (("names_en.json", ENGLISH), ("names_de.json", GERMAN)):
        api.upload_file(
            path_or_fileobj=json.dumps(names, ensure_ascii=False, indent=1).encode(),
            path_in_repo=fname,
            repo_id=REPO,
            repo_type="dataset",
        )
    print(f"https://huggingface.co/datasets/{REPO}")


if __name__ == "__main__":
    main()
