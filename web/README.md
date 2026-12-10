---
title: European Bird Classifier
emoji: 🐦
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
license: mit
models: [lakhaniabhi/convnext-tiny-european-birds]
datasets: [lakhaniabhi/european-birds-50]
short_description: 50 European bird species, runs in your browser
---

ConvNeXt-Tiny fine-tuned on 50 European bird species (99.3 % test accuracy on
1,000 held-out images), with English and German names. The int8 ONNX model
(34 MB, 99.3 % on the same test set) runs in the browser with onnxruntime-web,
so photos never leave the visitor's computer.

Code, training, Grad-CAM and the Keras vs PyTorch comparison:
https://github.com/abhisheklakhani-it/bird-species-classifier
