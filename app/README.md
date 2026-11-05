---
title: European Bird Classifier
emoji: 🐦
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.31.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
models: [lakhaniabhi/convnext-tiny-european-birds]
datasets: [lakhaniabhi/european-birds-50]
short_description: 50 European bird species, with Grad-CAM heatmaps
---

ConvNeXt-Tiny fine-tuned on 50 European bird species (99.3 % test accuracy on
1,000 held-out images), with English and German names and a Grad-CAM heatmap.

Code, training and the Keras vs PyTorch comparison:
https://github.com/abhisheklakhani-it/bird-species-classifier
