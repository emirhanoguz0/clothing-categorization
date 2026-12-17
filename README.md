# Clothing Categorization

An image analysis pipeline that finds every garment in a photo or a live camera feed, segments it and names its type. When the model is not confident, it does not guess a type; it reports only the main group (upper body, lower body, dress…).

Final project for the Deep Learning course, İzmir Bakırçay University (2026).

**Live demo:** https://emirhanoguz0.github.io/clothing-categorization/ — upload a photo or open your camera; the models run in your browser and nothing is uploaded.

## Team

- Emirhan Oğuz ([@emirhanoguz0](https://github.com/emirhanoguz0))
- Batuhan Parıltı ([@Baglare](https://github.com/Baglare))
- Muhammed Can Arıca ([@muhammedcanarica](https://github.com/muhammedcanarica))

## Pipeline

```mermaid
flowchart LR
  A[Photo / camera frame] --> B["Detection<br/>RF-DETR Seg Small<br/>8 classes, mask + box"]
  B --> C[Crop each garment]
  C --> D["Type<br/>4 × DINOv2 ViT-S/14<br/>16 types"]
  D --> E["Calibration<br/>temperature T = 0.625"]
  E --> F{"confidence ≥ 0.725?"}
  F -- yes --> G[Type, e.g. Jeans]
  F -- no --> H[Parent or main group, e.g. Lower body]
```

## Results

All type-model numbers are on held-out crops (validation 21,866, test 21,743) the model never trained on.

### Choosing the type model

Two backbones and several training setups were compared on the same data. Averaging four DINOv2 models gave the best result.

```mermaid
xychart-beta horizontal
  title "Type model, validation macro-F1"
  x-axis ["EffNet-B0 frozen", "DINOv2 frozen", "EffNet-B0 fine-tuned", "DINOv2 + MLP", "DINOv2 fine-tuned", "4 × DINOv2"]
  y-axis "Macro-F1" 0.6 --> 0.9
  bar [0.703, 0.769, 0.790, 0.822, 0.828, 0.846]
```

### Test set

| Metric | Result |
|---|---:|
| Accuracy | **90.9%** |
| Macro-F1 | **0.832** |
| Main-group accuracy (upper / lower / dress) | 98.9% |
| Calibration error (ECE) | 0.155 → **0.019** |
| Decides on | 91.8% of garments |
| Error where it decides | **5.9%** (9.1% without the threshold) |

Per-type F1 on the test set. Most confusions are between close types (jacket / coat, trousers / jeans); the threshold turns those into a parent class instead of a wrong answer.

```mermaid
xychart-beta horizontal
  title "Per-type F1, test set"
  x-axis ["Dress", "Shorts", "Skirt", "Tank top", "T-shirt", "Cardigan", "Jeans", "Shirt", "Sweater", "Leggings", "Hoodie", "Sweatpants", "Jacket", "Blazer", "Coat", "Trousers"]
  y-axis "F1" 0 --> 1
  bar [0.983, 0.955, 0.955, 0.903, 0.897, 0.895, 0.894, 0.890, 0.889, 0.859, 0.818, 0.798, 0.733, 0.721, 0.581, 0.533]
```

### Confidence you can trust

After temperature scaling, a 90% confidence means about 90% correct. The model can trade coverage for accuracy: answering fewer garments makes it wrong less often.

```mermaid
xychart-beta
  title "Error rate vs. share of garments answered (test)"
  x-axis ["80%", "83% (strict)", "90%", "92% (default)", "100%"]
  y-axis "Error (%)" 0 --> 10
  line [3.0, 3.6, 5.2, 5.9, 9.1]
```

Garment types the model was never trained on (capes, jumpsuits, vests) are separated from known types with AUROC 0.82; the default threshold already rejects 36% of them, the strict one 61%.

### Detection: RF-DETR or YOLO?

Measured on the same 56 photos:

| Model | Mask mAP | Time / frame |
|---|---:|---:|
| **RF-DETR Seg Small** | **0.557** | 35.5 ms |
| YOLO26s-Seg | 0.349 | 17.6 ms |

RF-DETR is twice as slow but produces clearly better masks, so we chose it.

### On different kinds of photos

Street and everyday photos, outside the training distribution:

| Metric | Result |
|---|---:|
| Main-group accuracy | 95% |
| Fine-grained type accuracy | 73.3% |
| Fine-grained, with a k-NN memory | 84.2% |

### Speed

- Local app (PyTorch + CUDA, RTX 3060 Laptop): about 0.3 s per frame, analysis ~3 FPS with a 30 FPS preview, ~540 MiB of GPU memory.
- Browser demo (ONNX Runtime Web, fp16): about 1.3 s per photo with WebGPU on the same laptop; slower on CPU-only devices.

## Data

The project is built on [Fashionpedia](https://fashionpedia.github.io/home/) (Jia et al., *Fashionpedia: Ontology, Segmentation, and an Attribute Localization Dataset*, ECCV 2020; annotations CC BY 4.0) and the team's own contributions: manual labeling and label review, and our own photos and camera footage for testing.

No training data or images are included in this repository.

## What is in this repository

Inference and interface code only. Training and data preparation code is not part of this release.

| Folder | Contents |
|---|---|
| `src/local_app/` | Local app: HTTP server, photo/camera interface, garment tracking |
| `src/garment_classifier/` | Type model: inference, calibration, abstention |
| `src/inference/`, `src/pipeline/` | Model adapters and the photo analysis pipeline |
| `src/model_contracts/` | Consistency checks for weights, class structure and configs |
| `scripts/` | `local_app.py` (starts the interface), photo analysis tools |
| `configs/` | Class structure, type taxonomy, ensemble and calibration settings |

The browser demo (ONNX Runtime Web, WebGPU with a CPU fallback) and its fp16 ONNX models live on the `gh-pages` branch. The local app needs the PyTorch weights:

```
python scripts/local_app.py --help
```
