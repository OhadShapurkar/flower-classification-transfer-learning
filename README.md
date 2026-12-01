# Probabilistic Flower Image Classification with Transfer Learning (VGG19 & YOLOv5)

A Deep Learning and Computer Vision project implementing multi-class probabilistic image classification on the **Oxford 102 Category Flower Dataset** using Transfer Learning with pretrained **VGG19** and **YOLOv5** architectures.

## Overview
The goal of this project is to classify flower images into 102 distinct botanical categories while outputting class probability distributions via Softmax. To ensure statistical reliability and prevent data-split bias, all models are evaluated across **two independent random data splits** (50% Train / 25% Validation / 25% Test).

## Dataset & Preprocessing
* **Primary Dataset:** [Oxford 102 Category Flower Dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) (8,189 images across 102 flower classes).
* **Additional Data:** None.
* **Data Splitting Strategy:**
  * **Training Set (50%, 4,094 images):** Used for model training and fine-tuning.
  * **Validation Set (25%, 2,047 images):** Used for hyperparameter tuning and model selection.
  * **Test Set (25%, 2,048 images):** Held-out set for final evaluation.
  * *Note: The random 50/25/25 split was repeated twice with different random seeds (123 and 456) to verify result consistency. All 102 classes appear in every subset of both splits.*
* **Preprocessing Pipeline:**
  * Image resizing to `224x224` for both VGG19 and YOLOv5.
  * Pixel normalization using ImageNet mean/std (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
  * Data augmentation applied to the training set only: random horizontal flips (p=0.5) and random rotations (±15°).
  * Label encoding from the original 1–102 range to 0–101.

## Model Architectures
Both pretrained backbones were adapted for 102-class probabilistic classification:

1. **VGG19 (Transfer Learning):**
   * Loaded with pretrained ImageNet weights.
   * The convolutional backbone (`features`) is **frozen**; the original fully connected classifier is kept and only its final layer is replaced with `Linear(4096, 102)`.
2. **YOLOv5 (Adapted for Classification):**
   * Pretrained `yolov5s` (COCO weights) loaded via `torch.hub`, used as a feature extractor (output of the layer preceding the Detect head).
   * Features are reduced with global average pooling and passed to a new `Linear(feat_dim, 102)` classification head.
   * Two-stage training: **Stage 1** trains the head only with the backbone frozen; **Stage 2** unfreezes the last 30 backbone layers and fine-tunes them with a smaller learning rate.

Class probabilities are obtained by applying Softmax to the output logits.

## Training & Evaluation
* **Framework:** Python (PyTorch / torchvision)
* **Loss Function:** Categorical Cross-Entropy Loss (`nn.CrossEntropyLoss`)
* **Optimizer & Hyperparameters:** Adam, batch size = 32
  * **VGG19:** LR = 1e-3, 10 epochs
  * **YOLOv5:** Stage 1 — LR = 1e-3, 2 epochs; Stage 2 — LR = 1e-4, 8 epochs
* **Tracked Metrics:** Training, validation, and test **Accuracy** and **Cross-Entropy Loss** curves plotted as a function of epochs (see [`results/`](results/)).

## Results Summary

| Model | Split 1 Test Accuracy | Split 2 Test Accuracy | Mean Test Accuracy |
| :--- | :---: | :---: | :---: |
| **VGG19** | 72.4% | 70.4% | 71.4% |
| **YOLOv5** | 77.0% | 78.3% | 77.7% |

*(Target benchmark of >70% test accuracy achieved by both models on both splits.)*

VGG19 converged quickly and stably with a small train/validation gap, needing only a replaced output layer. YOLOv5 reached higher final accuracy but required a multi-stage fine-tuning strategy, as the frozen-backbone stage alone (2 epochs) reached only ~22–24% test accuracy.

![VGG19 Split 1](results/vgg19_split1_curves.png)
![YOLOv5 Split 1](results/yolov5_split1_curves.png)

## Repository Structure
```text
├── notebooks/               # Jupyter notebook for preprocessing, training, and evaluation
├── src/                     # Modular Python scripts for data loading, models, and plotting
├── results/                 # Accuracy and Cross-Entropy loss curves across epochs
├── report.html              # Detailed methodology, layer breakdown, and experimental analysis
├── requirements.txt         # Python dependencies
└── README.md
```

## Setup & Usage
1. Clone the repository:
   ```bash
   git clone https://github.com/OhadShapurkar/flower-classification-transfer-learning.git
   cd flower-classification-transfer-learning
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the training and evaluation pipeline (the dataset is downloaded automatically to `data/oxford102`):
   ```bash
   python src/train.py
   ```
