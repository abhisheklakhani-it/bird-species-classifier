"""Load the leakage-free split, from data/split locally or from the Hugging Face Hub.

Both trainers get the same thing: a list of JPEG bytes and a numpy label array
per split, so Keras and PyTorch see exactly the same images.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HUB_REPO = "lakhaniabhi/european-birds-50"
LOCAL = Path("data/split")
SPLITS = ("train", "validation", "test")


@dataclass
class Split:
    images: list[bytes]
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def head(self, n: int) -> Split:
        """Every k-th image (rows are sorted by class), so a smoke run sees many classes."""
        idx = np.arange(0, len(self), max(1, len(self) // n))[:n]
        return Split([self.images[i] for i in idx], self.labels[idx])


def load(source: str = "auto") -> dict[str, Split]:
    """source: 'local' (data/split), 'hub' (HUB_REPO) or 'auto' (local if present)."""
    if source == "local" or (source == "auto" and (LOCAL / "train.parquet").exists()):
        tables = {s: pq.read_table(LOCAL / f"{s}.parquet") for s in SPLITS}
        return {
            s: Split(t["image"].to_pylist(), np.asarray(t["label"].to_pylist())) for s, t in tables.items()
        }
    from datasets import Image, load_dataset

    ds = load_dataset(HUB_REPO).cast_column("image", Image(decode=False))
    return {s: Split([r["bytes"] for r in ds[s]["image"]], np.asarray(ds[s]["label"])) for s in SPLITS}
