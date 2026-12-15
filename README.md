# Clothing Categorization

An image analysis pipeline that finds every garment in a photo or a live camera feed, segments it and names its type. When the model is not confident, it does not guess a type; it reports only the main group (upper body, lower body, dress…).

Final project for the Deep Learning course, İzmir Bakırçay University (2026).

**Live demo:** https://emirhanoguz0.github.io/clothing-categorization/: open your camera, a photo or a video and the models run in your browser (nothing is uploaded). Choose the 4-model ensemble or the single model (fast).

## Team

- Emirhan Oğuz ([@emirhanoguz0](https://github.com/emirhanoguz0))
- Batuhan Parıltı ([@Baglare](https://github.com/Baglare))
- Muhammed Can Arıca ([@muhammedcanarica](https://github.com/muhammedcanarica))

## Pipeline

```
photo / camera frame
  └─ 1. Detection    RF-DETR Seg Small, 8 garment classes, mask + box
  └─ 2. Cropping     each garment is cut out as its own image
  └─ 3. Type         ensemble of 4 × DINOv2 ViT-S/14, 16 types
  └─ 4. Calibration  temperature scaling (T = 0.625)
  └─ 5. Decision     confidence < 0.725 → main group instead of type
```

## Results

**Detection: RF-DETR or YOLO?** Measured on the same 56 photos:

| Model | Mask mAP | Time / frame |
|---|---:|---:|
| **RF-DETR Seg Small** | **0.557** | 35.5 ms |
| YOLO26s-Seg | 0.349 | 17.6 ms |

RF-DETR is twice as slow but produces clearly better masks, so we chose it.

**Type model** (validation macro-F1):

| Model | Macro-F1 |
|---|---:|
| EfficientNet-B0, frozen | 0.703 |
| EfficientNet-B0, fine-tuned | 0.790 |
| DINOv2 ViT-S/14, frozen | 0.769 |
| DINOv2, frozen + MLP head | 0.822 |
| DINOv2, fine-tuned | 0.828 |
| **4 × DINOv2 ensemble** | **0.846** |

**Test set:**

- Accuracy 90.9%, macro-F1 0.832.
- Expected calibration error (ECE) dropped from 0.155 to 0.019.
- The model makes a decision on 91.8% of samples, with a 5.9% error rate on those decisions. Without the threshold the error would be 9.1%.

**On different kinds of photos** (out of distribution):

- Main-group accuracy 95%.
- Fine-grained type accuracy 73.3%; 84.2% with a k-NN memory.

**Speed (local app, PyTorch + CUDA):** About 0.3 s per frame on an RTX 3060 Laptop; analysis at ~3 FPS, preview at 30 FPS. Uses about 540 MiB of GPU memory.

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

The browser demo (ONNX Runtime Web, WebGPU with a CPU fallback) lives on the `gh-pages` branch. The local app needs the PyTorch weights:

```
python scripts/local_app.py --help
```
