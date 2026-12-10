# bird-species-classifier

Which **European bird** is this? Transfer learning on 50 species that live in Europe (most of them in Germany), done twice: **Keras EfficientNetV2-B0** against **PyTorch ConvNeXt-Tiny**, on the same leakage-free split, with the same training budget and the same metric code. Experiments are tracked in **Weights & Biases** (including a sweep), **Grad-CAM** shows where each model looks, and a live demo with English and German names runs **in the browser** (int8 ONNX + onnxruntime-web, free static Hugging Face Space), with a Gradio app that adds Grad-CAM locally.

**[Live demo](https://huggingface.co/spaces/lakhaniabhi/european-bird-classifier)** · **[W&B report](https://forge.coreweave.com/wandb/lakhaniabhi-it-technische-universit-t-chemnitz/bird-species-classifier/reports/Bird-species-classifier:-Keras-vs-PyTorch-on-50-European-species--VmlldzoxODQzMDgzNw==)** · [Dataset](https://huggingface.co/datasets/lakhaniabhi/european-birds-50) · [Model](https://huggingface.co/lakhaniabhi/convnext-tiny-european-birds)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/Keras_3-TF_2.21-FF6F00?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![W&B](https://img.shields.io/badge/W%26B-sweeps-FFBE00?logo=weightsandbiases&logoColor=black)
![Gradio](https://img.shields.io/badge/Gradio-6.31-F97316)
[![CI](https://github.com/abhisheklakhani-it/bird-species-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/abhisheklakhani-it/bird-species-classifier/actions/workflows/ci.yml)

![Gradio demo: a hoopoe classified as Hoopoe · Wiedehopf with a Grad-CAM heatmap](docs/demo.png)

*The local Gradio app with Grad-CAM. The [live demo](https://huggingface.co/spaces/lakhaniabhi/european-bird-classifier) runs the same model in your browser:*

![Browser demo: top 5 for a hoopoe, computed with onnxruntime-web](docs/web_demo.png)

## Results

Test split: 1,000 images (20 per species), used once per model, never for any choice.

| | Keras EfficientNetV2-B0 | PyTorch ConvNeXt-Tiny |
|---|---|---|
| **Test accuracy** | 97.7 % (± 0.9) | **99.3 %** (± 0.5) |
| Test macro-F1 | 0.977 | **0.993** |
| Top-5 accuracy | 99.8 % | 99.7 % |
| Validation accuracy | 96.0 % | 98.6 % |
| Parameters | **6.0 M** | 27.9 M |
| Training time, 10 epochs on a T4 | 522 s | **351 s** |
| CPU latency, batch 1, M2 MacBook Air | **20 ms** (`tf.function`) | 40 ms (ONNX Runtime) |

**In the browser.** ConvNeXt exported to ONNX with only its Linear layers quantized to int8 shrinks from 111.5 MB to **33.8 MB** and still scores **99.3 %** on the same test set (same top-1 as PyTorch on 998 of 1,000 images, [`results/web_model.json`](results/web_model.json)). In Chrome on the M2 it takes about 0.3 s per photo with onnxruntime-web (single-threaded WebAssembly), and the browser and Python agree on every example photo to within 0.3 points.

± is the 95 % confidence interval. Raw numbers: [`results/comparison.json`](results/comparison.json), [`results/analysis.json`](results/analysis.json).

**The gap is real.** On the same 1,000 test images ConvNeXt is right where Keras is wrong 20 times, the reverse happens 4 times. McNemar's exact test gives **p = 0.0015**. Only 3 images fool both models.

**The trade-off.** ConvNeXt is more accurate and also finished its 10 epochs faster on the T4, despite 4.7× more parameters (the Keras time includes compiling two training phases). EfficientNetV2-B0 has 4.7× fewer parameters and is **2× faster on a CPU**. For a phone or a cheap server, the Keras model is the better deal; for the demo, accuracy wins.

**About latency, which is easy to measure wrong.** The first benchmark said Keras took 484 ms and ConvNeXt 114 ms. Both numbers were eager mode. Compiled with `tf.function`, Keras drops to 20 ms. PyTorch's macOS build has no oneDNN, so ConvNeXt's 7×7 depthwise convolutions take 313 ms there; exported to ONNX (outputs identical to 1e-5) it runs in 40 ms.

![Grad-CAM for 6 test images: image, Keras, ConvNeXt](docs/gradcam.png)

**What Grad-CAM shows.** Keras calls the bar-tailed godwit a whimbrel while looking at the long bill, the one feature the two share; ConvNeXt looks at the wing pattern and gets it right. The willow ptarmigan in row 2 is a fluffy chick, which neither model has seen enough of: both say house sparrow. On the hoopoe, Keras spreads over the whole bird while ConvNeXt focuses on the striped wing.

![The 15 hardest species](docs/hardest_species.png)

Keras's mistakes cluster in two places: **birds of prey** (golden eagle and peregrine falcon taken for a goshawk) and **swallow vs. house martin**, two small dark birds with white bellies. ConvNeXt gets every eagle, goshawk and peregrine right (it takes one merlin for a peregrine) and still mixes up the house martin.

## How it works

```mermaid
flowchart LR
    S[(BIRDS 525<br/>HF Hub copy)] -->|row groups of our<br/>50 species only| D[download.py<br/>180 MB of 1.9 GB]
    D --> P[split.py<br/>difference hash, near-duplicates grouped<br/>20 val + 20 test per species]
    P --> H[(HF dataset<br/>european-birds-50)]
    H --> K[train_keras.py<br/>EfficientNetV2-B0<br/>head, then full fine-tune]
    H --> W[sweep.py<br/>8 W&B trials, lr x augmentation<br/>validation only]
    W --> T[train_torch.py<br/>ConvNeXt-Tiny<br/>best lr + aug]
    K --> C[compare.py + analyze.py<br/>McNemar, CPU latency,<br/>Grad-CAM, hardest species]
    T --> C
    T --> G[Gradio app, local<br/>top-5 EN/DE + Grad-CAM]
    T --> O[export_web_model.py<br/>ONNX, int8 Linear layers]
    O --> WB[Static HF Space<br/>onnxruntime-web in the browser]
    K -.->|metrics| B[(W&B)]
    W -.-> B
    T -.-> B
```

**Data.** [BIRDS 525](https://www.kaggle.com/datasets/gpiosenka/100-bird-species) (CC0) is stored on the Hub as parquet files sorted by species in groups of 100 images, so `download.py` reads only the groups that contain our 50 species. The original split has only **5 test images per species**, and 4 of those 250 were near-copies of training images. `split.py` pools all 8,453 images, groups near-duplicates (64-bit difference hash, ≤ 4 bits apart: 34 groups), keeps each group in one split, and draws 20 validation and 20 test images per species. Result: 6,453 / 1,000 / 1,000, published as [european-birds-50](https://huggingface.co/datasets/lakhaniabhi/european-birds-50).

**Keras.** `EfficientNetV2B0` from `keras.applications` with its built-in preprocessing. Two epochs train only the new head with the backbone frozen, then 8 epochs fine-tune everything with AdamW, warmup and cosine decay. BatchNorm stays in inference mode (`training=False`), the standard way to fine-tune it without wrecking its statistics. Mixed precision on the GPU.

**PyTorch.** `convnext_tiny.fb_in22k_ft_in1k` from timm (pretrained on ImageNet-22k), AdamW with one epoch of warmup and cosine decay, AMP, `channels_last`. Augmentation levels: *light* (random resized crop from 80 %, flip), *medium* (+ colour jitter), *strong* (crop from 35 %, TrivialAugment, random erasing).

**Fair comparison.** Same images, same 10 epochs, same label smoothing (0.1), same batch size, and one numpy function (`metrics.py`) scores both. Each final run keeps its best epoch by validation accuracy and scores the test set exactly once.

**Sweep.** 8 Bayesian trials over the learning rate (3e-5 to 1e-3, log scale) and augmentation, 5 epochs each, scored on validation only:

| Trials | Augmentation | Learning rate | Validation accuracy |
|---|---|---|---|
| 7 | light | 5.9e-5 to 1.9e-4 | 98.4 to 98.5 % |
| 1 | strong | 6.1e-4 | 98.2 % |

The surface is flat: in that range the learning rate barely matters, and light augmentation beat strong. The final run used lr 1.17e-4 with light augmentation and reached its best validation score at epoch 4 of 10.

**Grad-CAM** ([`gradcam.py`](src/birdclf/gradcam.py)) takes the gradient of the class score (before softmax) with respect to the last feature map, averages it per channel and sums the weighted channels. Both frameworks give a 7×7 map. Tests check it on a model built so the right answer is known: a score that only depends on the top-left patch must light up the top-left.

**Training on Colab.** The Mac has 8 GB of RAM, so [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) is generated from the repo's own source files (`scripts/make_colab_notebook.py`) and runs everything on a free T4, reading the W&B key from Colab secrets.

## What I learned

- **Check the split before trusting the score.** The original test set was 250 images with leaks. With 20 per species the confidence interval is ±0.5 to ±0.9 points instead of ±1 to ±2, which is what makes the McNemar test possible.
- **One accuracy number hides the useful part.** 97.7 % vs 99.3 % sounds small. The per-species chart shows where Keras fails (raptors, swallows), and Grad-CAM shows why (the long bill shared by godwit and whimbrel).
- **Benchmark the way you would deploy.** Eager-mode timings ranked the models the wrong way round. Graph mode and ONNX Runtime flipped the result.
- **A sweep can tell you there is nothing to tune.** Seven trials within 0.1 points means the learning rate isn't the bottleneck on this data, so effort is better spent elsewhere (harder data, real photos).
- **Plan for the hosting to change.** When it was time to publish, Hugging Face had started asking for a PRO plan to run Gradio Spaces on free CPUs. Moving inference into the visitor's browser kept the demo free, and photos never leave the visitor's machine. The first int8 export failed in the browser because onnxruntime-web has no `ConvInteger` kernel; quantizing only the Linear layers fixed it, and ConvNeXt keeps most of its weights there anyway.
- **Gradio 6 examples don't run on click by default.** Clicking an example only filled in the photo. Taking the demo screenshot caught it before the Space went live; `run_on_click=True` fixes it.

## Files

| Path | What it does |
|---|---|
| `src/birdclf/species.py` | The 50 species with English and German names |
| `src/birdclf/download.py` | Reads only our species' row groups from the Hub copy of BIRDS 525 |
| `src/birdclf/split.py` | Difference hash, near-duplicate groups, 20/20 per species split |
| `src/birdclf/publish_data.py` | Pushes the split to the HF Hub with a dataset card |
| `src/birdclf/data.py` | Loads the split from disk or the Hub (same bytes for both frameworks) |
| `src/birdclf/train_keras.py` | EfficientNetV2-B0, two-phase fine-tune, W&B logging |
| `src/birdclf/train_torch.py` | ConvNeXt-Tiny, AMP, W&B logging, `--sweep` mode never touches test |
| `src/birdclf/sweep.py` | W&B Bayesian sweep over lr and augmentation |
| `src/birdclf/metrics.py` | Accuracy, top-5, macro-F1, confusions, McNemar's exact test |
| `src/birdclf/gradcam.py` | Grad-CAM for PyTorch and Keras, heatmap overlay |
| `src/birdclf/compare.py` | Runs on Colab: comparison table, Grad-CAM grid |
| `src/birdclf/analyze.py` | Runs locally: McNemar, fair CPU latency (incl. ONNX), hardest-species chart |
| `app/` | Gradio demo with Grad-CAM (runs locally) |
| `web/` | Browser demo for the static HF Space (onnxruntime-web) |
| `scripts/` | Colab notebook generator, ONNX/int8 export for the browser, HF publishing, W&B report |

## Running it

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m birdclf.download      # 50 species from the Hub (~2 min)
uv run python -m birdclf.split         # leakage-free split into data/split
uv run pytest                          # 14 tests, no network, GPU or data needed

# Training needs a GPU: upload notebooks/train_colab.ipynb to Colab (T4), add WANDB_API_KEY
# as a secret, Run all, then unzip bird_results.zip here. Or on any CUDA machine:
uv run --extra keras python -m birdclf.train_keras
uv run python -m birdclf.sweep --count 8
uv run python -m birdclf.train_torch --lr 1.17e-4 --aug light

uv run --group app python app/app.py   # the Gradio demo on http://127.0.0.1:7860

# Browser demo: export + check the ONNX files, then serve web/ (model loads from the HF model repo)
uv run --group app --with onnx --with onnxruntime --with onnxscript python scripts/export_web_model.py
python -m http.server -d web 8000      # http://127.0.0.1:8000
```

## Limitations

- **The images are easy.** BIRDS 525 photos are tight crops with the bird in the middle, and ImageNet pretraining already includes many birds. Real garden photos (small bird, branches, bad light) will score lower; the demo says so.
- **ConvNeXt got a sweep, Keras didn't.** The Keras run used standard settings. The sweep found the learning rate hardly matters for ConvNeXt, but a tuned Keras run could close part of the gap.
- **One seed per model.** The difference is significant on this test set (McNemar), but run-to-run variation from the random seed was not measured.
- **20 test images per species.** Per-species accuracy moves in 5-point steps, so the hardest-species chart shows tendencies, not precise rankings.
- **Labels were not re-checked.** The dataset was collected from the web; the ptarmigan chick shows that some images are unusual for their class.

## Next steps

- [ ] Test on real photos, e.g. a few hundred observations per species from iNaturalist in Germany
- [ ] Tune the Keras run with the same sweep, and run both with 3 seeds
- [ ] Export EfficientNetV2-B0 to TFLite and measure it on a phone
- [ ] Add "not one of the 50 species" detection instead of always picking one
