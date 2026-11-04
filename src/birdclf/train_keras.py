"""Keras: fine-tune EfficientNetV2-B0 (ImageNet pretrained) and log to W&B.

Same split, same 10-epoch budget, same label smoothing and the same metrics
code as the PyTorch run, so the two can be compared fairly.

    python -m birdclf.train_keras             # final run, scores test once
    python -m birdclf.train_keras --smoke     # CPU check, 64 images, no W&B

Two phases, the standard Keras recipe: train only the new head with the
backbone frozen, then unfreeze the backbone (BatchNorm stays in inference
mode) and fine-tune everything with a lower learning rate.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

from birdclf import data
from birdclf.metrics import summarize, top_confusions
from birdclf.species import ENGLISH

DEFAULTS = {
    "head_epochs": 2,
    "head_lr": 1e-3,
    "epochs": 10,  # total, including the head epochs
    "lr": 1e-4,
    "batch_size": 64,
    "weight_decay": 0.05,
    "label_smoothing": 0.1,
    "seed": 42,
}


def to_dataset(split: data.Split, batch: int, shuffle: bool, seed: int) -> tf.data.Dataset:
    def decode(b, y):
        img = tf.image.resize(tf.io.decode_jpeg(b, channels=3), (224, 224))
        return img, tf.one_hot(y, len(ENGLISH))  # 0..255 floats: the model rescales itself

    ds = tf.data.Dataset.from_tensor_slices((split.images, split.labels.astype("int32")))
    if shuffle:
        ds = ds.shuffle(len(split), seed=seed, reshuffle_each_iteration=True)
    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def build_model(weights: str | None = "imagenet") -> tuple[keras.Model, keras.Model]:
    """Returns (full model, backbone). Augmentation layers only act during training."""
    augment = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomZoom((-0.3, 0.0)),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.2),
            layers.RandomBrightness(0.2, value_range=(0, 255)),
        ],
        name="augment",
    )
    backbone = keras.applications.EfficientNetV2B0(
        include_top=False, weights=weights, include_preprocessing=True, pooling="avg"
    )
    inputs = keras.Input((224, 224, 3))
    x = backbone(augment(inputs), training=False)  # keeps BatchNorm statistics frozen
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(len(ENGLISH), activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="efficientnetv2_b0_birds"), backbone


def cosine(lr: float, steps: int) -> keras.optimizers.schedules.LearningRateSchedule:
    warmup = max(1, steps // 10)
    return keras.optimizers.schedules.CosineDecay(
        0.0, decay_steps=max(1, steps - warmup), warmup_target=lr, warmup_steps=warmup
    )


def run(cfg: dict, smoke: bool, out: Path, use_wandb: bool) -> dict:
    keras.utils.set_random_seed(cfg["seed"])
    gpu = tf.config.list_physical_devices("GPU")
    if gpu:
        keras.mixed_precision.set_global_policy("mixed_float16")
    splits = data.load()
    if smoke:
        splits = {k: v.head(64) for k, v in splits.items()}
    train = to_dataset(splits["train"], cfg["batch_size"], True, cfg["seed"])
    val = to_dataset(splits["validation"], 128, False, cfg["seed"])
    test = to_dataset(splits["test"], 128, False, cfg["seed"])

    callbacks = []
    wb = None
    if use_wandb:
        import wandb
        from wandb.integration.keras import WandbMetricsLogger

        wb = wandb.init(
            project="bird-species-classifier",
            config=cfg,
            job_type="train",
            tags=["keras", "efficientnetv2-b0"],
        )
        callbacks.append(WandbMetricsLogger())

    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "efficientnetv2_b0.keras"
    callbacks.append(keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True))
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=cfg["label_smoothing"])
    model, backbone = build_model(None if smoke else "imagenet")
    steps_per_epoch = math.ceil(len(splits["train"]) / cfg["batch_size"])

    t0 = time.time()
    # Phase 1: new head only.
    backbone.trainable = False
    model.compile(
        keras.optimizers.AdamW(cfg["head_lr"], weight_decay=cfg["weight_decay"]), loss, metrics=["accuracy"]
    )
    h1 = model.fit(train, validation_data=val, epochs=cfg["head_epochs"], callbacks=callbacks, verbose=2)
    # Phase 2: everything, lower learning rate with warmup + cosine.
    backbone.trainable = True
    fine_epochs = cfg["epochs"] - cfg["head_epochs"]
    model.compile(
        keras.optimizers.AdamW(
            cosine(cfg["lr"], fine_epochs * steps_per_epoch), weight_decay=cfg["weight_decay"]
        ),
        loss,
        metrics=["accuracy"],
    )
    h2 = model.fit(
        train,
        validation_data=val,
        initial_epoch=cfg["head_epochs"],
        epochs=cfg["epochs"],
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.time() - t0

    val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    best = keras.models.load_model(ckpt)
    val_probs = best.predict(val, verbose=0)
    probs = best.predict(test, verbose=0)
    result = {
        "framework": "keras",
        "model": "EfficientNetV2B0",
        "config": cfg,
        "best_epoch": int(np.argmax(val_acc)) + 1,
        "train_seconds": round(train_seconds, 1),
        "params_m": round(best.count_params() / 1e6, 2),
        "device": tf.config.experimental.get_device_details(gpu[0]).get("device_name", "gpu")
        if gpu
        else "cpu",
        "validation": summarize(val_probs, splits["validation"].labels),
        "test": summarize(probs, splits["test"].labels),
        "test_confusions": top_confusions(probs.argmax(1), splits["test"].labels, ENGLISH),
    }
    np.save(out / "keras_test_probs.npy", probs)
    (out / "keras_result.json").write_text(json.dumps(result, indent=2))
    if wb:
        wb.summary.update(
            {
                "best_epoch": result["best_epoch"],
                "train_seconds": result["train_seconds"],
                **{f"best_val/{k}": v for k, v in result["validation"].items()},
                **{f"test/{k}": v for k, v in result["test"].items()},
            }
        )
        wb.finish()
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=1))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    for k, v in DEFAULTS.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = p.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULTS}
    if a.smoke:
        cfg.update(head_epochs=1, epochs=2, batch_size=16)
    run(cfg, a.smoke, a.out, use_wandb=not (a.smoke or a.no_wandb))


if __name__ == "__main__":
    main()
