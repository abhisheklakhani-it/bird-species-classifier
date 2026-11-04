"""Grad-CAM for both models: which pixels pushed the prediction towards a class.

Grad-CAM (Selvaraju et al., 2017): take the last convolutional feature map A
(C x h x w), the gradient of the class score with respect to it, average the
gradient over space to get one weight per channel, and sum the channels:
cam = ReLU(sum_c w_c * A_c). Upsampled to the image, it is a coarse heatmap.
"""

from __future__ import annotations

import numpy as np


def normalize(cam: np.ndarray) -> np.ndarray:
    cam = np.maximum(cam, 0)
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a 0..1 heatmap (any size) over a uint8 RGB image with the 'jet' colormap."""
    from matplotlib import colormaps
    from PIL import Image

    h, w = image.shape[:2]
    cam = np.asarray(Image.fromarray(np.uint8(255 * cam)).resize((w, h), Image.BILINEAR)) / 255
    heat = colormaps["jet"](cam)[..., :3] * 255
    return np.uint8((1 - alpha) * image + alpha * heat)


def torch_gradcam(model, x, class_idx: int | None = None, layer=None) -> tuple[np.ndarray, np.ndarray]:
    """x: (1, 3, H, W) normalized tensor. Returns (cam h x w in 0..1, class probabilities).

    layer defaults to the last ConvNeXt stage (timm `model.stages[-1]`).
    """
    import torch

    layer = layer if layer is not None else model.stages[-1]
    store = {}
    handle = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    model.eval()
    try:
        with torch.enable_grad():
            logits = model(x)
            idx = int(logits.argmax(1)) if class_idx is None else class_idx
            act = store["a"]
            (grad,) = torch.autograd.grad(logits[0, idx], act)
    finally:
        handle.remove()
    weights = grad[0].mean(dim=(1, 2))  # one weight per channel
    cam = (weights[:, None, None] * act[0]).sum(0).detach().cpu().numpy()
    return normalize(cam), logits.softmax(1)[0].detach().cpu().numpy()


def keras_gradcam(
    model, image: np.ndarray, class_idx: int | None = None, layer_name: str = "top_activation"
) -> tuple[np.ndarray, np.ndarray]:
    """image: (H, W, 3) 0..255. Works on the model from train_keras.build_model."""
    import tensorflow as tf

    backbone = next(m for m in model.layers if m.name.startswith("efficientnetv2"))
    feats = tf.keras.Model(backbone.inputs, [backbone.get_layer(layer_name).output, backbone.output])
    head = model.layers[-1]  # Dense softmax (dropout is a no-op at inference)
    x = tf.convert_to_tensor(image[None].astype("float32"))
    with tf.GradientTape() as tape:
        act, pooled = feats(x, training=False)
        # Class score before softmax, as in the paper (softmax gradients saturate).
        logits = tf.matmul(tf.cast(pooled, "float32"), head.kernel) + head.bias
        probs = tf.nn.softmax(logits)
        idx = int(tf.argmax(logits[0])) if class_idx is None else class_idx
        score = logits[0, idx]
    grad = tape.gradient(score, act)
    weights = tf.reduce_mean(grad[0], axis=(0, 1))
    cam = tf.reduce_sum(act[0] * weights, axis=-1).numpy()
    return normalize(cam), probs[0].numpy()
