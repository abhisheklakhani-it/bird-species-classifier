"""Download the 50 European species from the BIRDS 525 copy on the Hugging Face Hub.

The parquet files are sorted by label and stored in row groups of 100 images,
so only the row groups that contain our species are fetched (about 170 MB
instead of 1.9 GB). Output: data/raw/{train,validation,test}.parquet with the
original split, the JPEG bytes and our 0..49 label.

    uv run python -m birdclf.download
"""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from birdclf.species import CLASSES

REPO = "yashikota/birds-525-species-image-classification"
OUT = Path("data/raw")


def source_names() -> list[str]:
    """The 526 class names of the source dataset, index = source label."""
    info = HfApi().dataset_info(REPO)
    names = info.card_data["dataset_info"]["features"][1]["dtype"]["class_label"][
        "names"
    ]
    return [names[str(i)] for i in range(len(names))]


def fetch_split(fs: HfFileSystem, split: str, wanted: dict[int, int]) -> pa.Table:
    files = sorted(fs.glob(f"datasets/{REPO}/data/{split}-*.parquet"))
    parts = []
    for f in files:
        pf = pq.ParquetFile(fs.open(f))
        col = [
            pf.metadata.schema.column(j).path for j in range(pf.metadata.num_columns)
        ].index("label")
        for i in range(pf.metadata.num_row_groups):
            stats = pf.metadata.row_group(i).column(col).statistics
            if not any(stats.min <= s <= stats.max for s in wanted):
                continue
            t = pf.read_row_group(i)
            t = t.filter(pc.is_in(t["label"], value_set=pa.array(list(wanted))))
            if t.num_rows:
                parts.append(t)
    t = pa.concat_tables(parts)
    labels = [wanted[v] for v in t["label"].to_pylist()]
    images = t["image"].combine_chunks().field("bytes")
    return pa.table(
        {
            "image": images,
            "label": pa.array(labels, pa.int16()),
            "split": [split] * len(labels),
        }
    )


def main() -> None:
    names = source_names()
    missing = set(CLASSES) - set(names)
    assert not missing, f"not in the source dataset: {missing}"
    wanted = {names.index(c): i for i, c in enumerate(CLASSES)}  # source label -> ours

    fs = HfFileSystem()
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        t = fetch_split(fs, split, wanted)
        pq.write_table(t, OUT / f"{split}.parquet")
        n_cls = len(set(t["label"].to_pylist()))
        mb = sum(len(b) for b in t["image"].to_pylist()) / 2**20
        print(f"{split}: {t.num_rows} images, {n_cls} classes, {mb:.0f} MB")


if __name__ == "__main__":
    main()
