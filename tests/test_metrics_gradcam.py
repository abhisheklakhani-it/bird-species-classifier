import numpy as np
import torch
from PIL import Image
from torch import nn

from birdclf import gradcam
from birdclf.compare import pick_examples
from birdclf.metrics import macro_f1, summarize, top_confusions
from birdclf.train_torch import eval_transform, train_transform


def test_summarize_known_values():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    labels = np.array([0, 1, 1, 2])
    m = summarize(probs, labels)
    assert m["accuracy"] == 0.75
    assert m["top5_accuracy"] == 1.0
    # class 0: tp1 fp1 -> 2/3; class 1: tp1 fn1 -> 2/3; class 2: 1
    assert np.isclose(m["macro_f1"], (2 / 3 + 2 / 3 + 1) / 3)


def test_macro_f1_counts_missing_classes_as_zero():
    assert macro_f1(np.array([0, 0]), np.array([0, 0]), 2) == 0.5


def test_top_confusions_sorted():
    names = ["a", "b", "c"]
    out = top_confusions(np.array([1, 1, 2, 0]), np.array([0, 0, 0, 0]), names, k=2)
    assert out[0] == {"true": "a", "predicted": "b", "count": 2}
    assert len(out) == 2


class Tiny(nn.Module):
    """Mimics timm's ConvNeXt layout: model.stages[-1] is the last feature map."""

    def __init__(self, n=5):
        super().__init__()
        self.stages = nn.Sequential(
            nn.Conv2d(3, 4, 3, stride=4, padding=1), nn.Conv2d(4, 8, 3, stride=2, padding=1)
        )
        self.head = nn.Linear(8, n)

    def forward(self, x):
        return self.head(self.stages(x).mean((2, 3)))


def test_torch_gradcam_shape_range_and_probs():
    torch.manual_seed(0)
    cam, probs = gradcam.torch_gradcam(Tiny(), torch.randn(1, 3, 64, 64))
    assert cam.shape == (8, 8)
    assert cam.min() >= 0 and np.isclose(cam.max(), 1) or cam.max() == 0
    assert np.isclose(probs.sum(), 1, atol=1e-5)


def test_torch_gradcam_finds_the_bright_patch():
    """A model that scores 'brightness in the top-left' must light up the top-left."""

    class Patch(nn.Module):
        def __init__(self):
            super().__init__()
            conv = nn.Conv2d(3, 1, 1, bias=False)  # feature = red channel
            with torch.no_grad():
                conv.weight.copy_(torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1))
            self.stages = nn.Sequential(conv)

        def forward(self, x):
            s = self.stages(x).mean((1, 2, 3))
            return torch.stack([s, -s], 1)

    x = torch.zeros(1, 3, 8, 8)
    x[0, 0, :2, :2] = 5.0
    cam, _ = gradcam.torch_gradcam(Patch(), x, class_idx=0)
    assert cam[:2, :2].min() == 1.0 and cam[4:, 4:].max() == 0.0


def test_overlay_resizes_and_keeps_dtype():
    img = np.zeros((224, 224, 3), np.uint8)
    out = gradcam.overlay(img, np.eye(7))
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8


def test_transforms_give_normalized_224_tensors():
    im = Image.fromarray(np.full((224, 224, 3), 128, np.uint8))
    for aug in ("light", "medium", "strong"):
        assert train_transform(aug)(im).shape == (3, 224, 224)
    x = eval_transform()(im)
    assert x.shape == (3, 224, 224) and abs(float(x.mean())) < 0.5


def test_pick_examples_mixes_wrong_and_right():
    labels = np.arange(20) % 5
    kp = labels.copy()
    tp = labels.copy()
    kp[:4] = (kp[:4] + 1) % 5  # 4 mistakes
    idx = pick_examples(labels, kp, tp)
    assert len(idx) == 6 == len(set(idx))
    assert sum(i < 4 for i in idx) == 3


def test_mcnemar_exact():
    from birdclf.metrics import mcnemar_exact

    a = np.array([True] * 10 + [False] * 0 + [True] * 4)
    b = np.array([True] * 10 + [True] * 0 + [False] * 4)
    r = mcnemar_exact(a, b)
    assert (r["only_a_right"], r["only_b_right"]) == (4, 0)
    assert np.isclose(r["p_value"], 2 / 16)  # 2 * P(X <= 0), X ~ Bin(4, 0.5)
    assert mcnemar_exact(a, a)["p_value"] == 1.0
