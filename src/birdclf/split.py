"""Re-split the 50-species subset without near-duplicate leakage.

The original BIRDS 525 split has only 5 validation and 5 test images per
species, and a few test images are near-copies of training images. Here all
images are pooled, near-duplicates (difference hash within HAMMING bits) are
grouped so a group never spans two splits, and each species gets
N_TEST test and N_VAL validation images; the rest is training data.

    uv run python -m birdclf.split
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

RAW = Path("data/raw")
OUT = Path("data/split")
N_VAL = 20
N_TEST = 20
HAMMING = 4
SEED = 42


def dhash(image_bytes: bytes) -> np.ndarray:
    """64-bit difference hash: is each pixel brighter than its left neighbour (9x8 grey)."""
    im = Image.open(io.BytesIO(image_bytes)).convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def duplicate_groups(hashes: np.ndarray, max_dist: int = HAMMING) -> np.ndarray:
    """Union-find over all pairs within max_dist bits; returns a group id per image."""
    n = len(hashes)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    h = hashes.astype(np.uint8)
    for i in range(n - 1):
        close = np.flatnonzero((h[i + 1 :] != h[i]).sum(1) <= max_dist) + i + 1
        for j in close:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def assign_splits(
    labels: np.ndarray, groups: np.ndarray, n_val: int, n_test: int, seed: int
) -> np.ndarray:
    """Per class, fill test then val with whole groups in random order; the rest is train."""
    rng = np.random.default_rng(seed)
    split = np.full(len(labels), "train", dtype=object)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        group_ids = np.unique(groups[idx])
        rng.shuffle(group_ids)
        quota = {"test": n_test, "validation": n_val}
        for g in group_ids:
            members = idx[groups[idx] == g]
            for name in ("test", "validation"):
                if quota[name] >= len(members):
                    split[members] = name
                    quota[name] -= len(members)
                    break
            if not any(quota.values()):
                break
    return split


def main() -> None:
    t = pa.concat_tables(
        [pq.read_table(RAW / f"{s}.parquet") for s in ("train", "validation", "test")]
    )
    images = t["image"].to_pylist()
    labels = np.array(t["label"].to_pylist())
    hashes = np.array([dhash(b) for b in images])
    groups = duplicate_groups(hashes)
    split = assign_splits(labels, groups, N_VAL, N_TEST, SEED)

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "near_duplicate_groups": int(sum(np.bincount(groups) > 1)),
        "hamming": HAMMING,
    }
    for name in ("train", "validation", "test"):
        m = split == name
        out = pa.table(
            {
                "image": [b for b, k in zip(images, m) if k],
                "label": pa.array(labels[m], pa.int16()),
            }
        )
        pq.write_table(out, OUT / f"{name}.parquet")
        summary[name] = int(m.sum())
        print(
            f"{name}: {m.sum()} images, per class {np.bincount(labels[m]).min()}-{np.bincount(labels[m]).max()}"
        )
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not set(groups[split == a]) & set(groups[split == b]), (
            f"group leak {a}/{b}"
        )
    print(summary)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
