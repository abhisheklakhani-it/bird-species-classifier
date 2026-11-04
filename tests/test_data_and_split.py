import io

import numpy as np
import pytest
from PIL import Image

from birdclf import split
from birdclf.data import Split
from birdclf.species import CLASSES, ENGLISH, GERMAN, SPECIES


def jpeg(arr: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


@pytest.fixture
def images():
    rng = np.random.default_rng(0)
    # Smooth random images (noise would make every hash bit random after JPEG).
    base = [np.uint8(np.kron(rng.integers(0, 255, (8, 8, 3)), np.ones((28, 28, 1)))) for _ in range(6)]
    return base


def test_fifty_unique_species_with_both_names():
    assert len(SPECIES) == len(CLASSES) == 50
    assert CLASSES == sorted(CLASSES)
    assert len(set(ENGLISH)) == 50 and all(GERMAN)


def test_dhash_survives_recompression_but_separates_images(images):
    a = split.dhash(jpeg(images[0], 95))
    b = split.dhash(jpeg(images[0], 60))
    c = split.dhash(jpeg(images[1], 95))
    assert (a != b).sum() <= split.HAMMING
    assert (a != c).sum() > split.HAMMING


def test_near_duplicates_share_a_group(images):
    blobs = [jpeg(images[0], 95), jpeg(images[0], 70), jpeg(images[1]), jpeg(images[2])]
    groups = split.duplicate_groups(np.array([split.dhash(b) for b in blobs]))
    assert groups[0] == groups[1]
    assert len({groups[0], groups[2], groups[3]}) == 3


def test_assign_splits_quotas_and_no_group_leak():
    labels = np.repeat([0, 1], 30)
    groups = np.arange(60)
    groups[[0, 1, 2]] = 0  # one group of 3 near-copies in class 0
    groups[[30, 31]] = 30
    s = split.assign_splits(labels, groups, n_val=5, n_test=5, seed=1)
    for c in (0, 1):
        assert (s[labels == c] == "test").sum() == 5
        assert (s[labels == c] == "validation").sum() == 5
    assert len(set(s[[0, 1, 2]])) == 1 and len(set(s[[30, 31]])) == 1
    again = split.assign_splits(labels, groups, n_val=5, n_test=5, seed=1)
    assert (s == again).all()


def test_head_spreads_over_classes():
    sp = Split([b""] * 100, np.repeat(np.arange(10), 10))
    h = sp.head(10)
    assert len(h) == 10 and len(set(h.labels.tolist())) == 10
