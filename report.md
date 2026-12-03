# Report: Flower Classification with Transfer Learning (VGG19 vs. YOLOv5)

**Source notebook:** `notebooks/flower_classification_vgg19_yolov5.ipynb` (Assignment No. 4)
**Environment (from outputs):** Google Colab (`/content` paths), PyTorch + torchvision, Ultralytics YOLOv5 via `torch.hub`, CUDA if available

---

## 1. Executive Summary

The notebook compares two ImageNet/COCO-pretrained architectures, **VGG19** and **YOLOv5s**, adapted with transfer learning to classify the **Oxford 102 Flowers** dataset (8,189 images, 102 classes). Each model is trained on **two independent random 50/25/25 splits** to check that the results hold across splits.

**Main takeaways:**

- **YOLOv5s achieved the higher final test accuracy:** 77.0% (Split 1) and 78.3% (Split 2), for a mean of **77.7%**.
- **VGG19 reached** 72.4% (Split 1) and 70.4% (Split 2), for a mean of **71.4%**. That is about **6.3 percentage points** below YOLOv5.
- YOLOv5 also had lower final test loss (0.84–0.88 vs. 1.17–1.24).
- The two models behaved very differently during training. VGG19 learned quickly but plateaued around epoch 7–8. YOLOv5 learned little while its backbone was frozen (≈22–24% test accuracy) and improved sharply once backbone layers were unfrozen. It was still improving at the last epoch.
- Results were consistent across the two splits (within about 2 points for each model).

---

## 2. Data & Methodology

### 2.1 Data

| Item | Value (from notebook output) |
|---|---|
| Dataset | Oxford 102 Flowers (`102flowers.tgz`, `imagelabels.mat`, downloaded from robots.ox.ac.uk) |
| Images | 8,189 |
| Classes | 102 (labels 1–102, remapped to 0–101) |
| Split scheme | Random shuffle, 50% train / 25% val / 25% test (the official dataset split is **not** used) |
| Splits | Split 1 (seed 123), Split 2 (seed 456) |
| Sizes per split | Train 4,094 · Val 2,047 · Test 2,048 |
| Class coverage | All 102 classes present in every subset of both splits |

Assertions in the code confirm that train, val and test do not overlap in either split.

### 2.2 Preprocessing

Both models use the **same** pipeline:

- **Resize** to 224×224 (no aspect-ratio-preserving crop).
- **Normalize** with ImageNet mean/std `(0.485, 0.456, 0.406) / (0.229, 0.224, 0.225)`.
- **Training-only augmentation:** random horizontal flip (p = 0.5) and random rotation (±15°).
- **Validation/test:** resize and normalize only, with no augmentation.
- A custom `Oxford102Dataset` returns `(image, label)` pairs. DataLoaders use batch size 32 and 2 workers, and shuffle only the training set. That gives 128 / 64 / 64 batches for train / val / test.

### 2.3 Models

| | VGG19 | YOLOv5s classifier |
|---|---|---|
| Pretraining | ImageNet (`IMAGENET1K_V1`) | COCO (`ultralytics/yolov5`, `yolov5s`) |
| Adaptation | Conv backbone (`features`) frozen; final linear layer replaced with 4096→102 | Detection model frozen. A forward hook captures the feature map from the second-to-last module, which is global-average-pooled and fed to a new `nn.Linear` head |
| Trainable tensors (initial) | 6 / 38. All three fully connected layers of the VGG classifier stay trainable, not only the new last layer | 2 / 122 (head weight + bias only) |
| Training schedule | 10 epochs, Adam, LR 1e-3 | **Stage 1:** 2 epochs, head only, LR 1e-3 → **Stage 2:** 8 epochs with the "last 30" backbone modules unfrozen, LR 1e-4 |
| Loss | Cross-entropy | Cross-entropy |

Both models use the same training/evaluation loop (`train_model_vgg19`), and a new Adam optimizer is created for each stage. Train, validation **and test** metrics are logged every epoch. The notebook states that test metrics were recorded for analysis only and not used to select hyperparameters. The reported "final" results are the **last-epoch** values; no checkpoint is selected on validation performance.

---

## 3. Key Findings & Results

### 3.1 Final test performance (last epoch)

| Model | Split | Final Test Accuracy | Final Test Loss |
|---|---|---|---|
| VGG19 | Split 1 | **0.7241** | 1.1679 |
| VGG19 | Split 2 | **0.7041** | 1.2363 |
| YOLOv5s | Split 1 | **0.7700** | 0.8822 |
| YOLOv5s | Split 2 | **0.7832** | 0.8382 |

| Model | Mean final test acc. | Spread across splits |
|---|---|---|
| VGG19 | 71.4% | 2.0 pts |
| YOLOv5s | 77.7% | 1.3 pts |

### 3.2 Training trajectory highlights

**VGG19** (10 epochs):

| Split | Epoch 1 test acc | Best val acc (epoch) | Test acc at best-val epoch | Final train / val / test acc |
|---|---|---|---|---|
| 1 | 0.380 | 0.749 (ep 8) | 0.744 | 0.642 / 0.732 / 0.724 |
| 2 | 0.308 | 0.717 (ep 8) | 0.709 | 0.645 / 0.702 / 0.704 |

**YOLOv5s** (2 + 8 epochs):

| Split | End of Stage 1 test acc | Stage 2 ep 1 test acc | Best val acc (epoch) | Final train / val / test acc |
|---|---|---|---|---|
| 1 | 0.217 | 0.404 | 0.762 (final) | 0.920 / 0.762 / 0.770 |
| 2 | 0.237 | 0.458 | 0.795 (final) | 0.916 / 0.795 / 0.783 |

### 3.3 Visual outputs

- A strip of 10 sample images with their raw labels (the first 10 files in sorted order).
- Four accuracy and cross-entropy loss figures, one per model/split pair, with train, val and test curves. They plot the logged per-epoch values shown in the tables above.

---

## 4. Interpretation & Analysis

### 4.1 VGG19: fast start, early plateau, train accuracy *below* val/test accuracy

- VGG19 passes 50% validation accuracy by epoch 2. This shows that frozen ImageNet convolutional features already separate flower classes well.
- **Plateau:** Validation loss stops improving after epoch 7–8 on both splits. Split 1 goes 1.026 → 1.056. Split 2 reaches its minimum of 1.154 at epoch 7, then sits at 1.21–1.24. Validation accuracy also dips slightly over the last two epochs (Split 1: 0.749 → 0.732; Split 2: 0.717 → 0.702).
- **Anomaly: training accuracy (≈64%) is roughly 6–9 points *below* validation/test accuracy throughout.** This follows from how the code measures it. Training accuracy is computed in `model.train()` mode, so the dropout layers in VGG's classifier are active, and on augmented images. Validation and test run in eval mode on clean images. So this gap points to heavy regularization and possible under-fitting, not "good generalization" in the usual sense. Training loss is still falling (1.70 at epoch 10), so the classifier head has room to fit more.

### 4.2 YOLOv5s: weak frozen features, large gain from fine-tuning, emerging overfitting

- **Stage 1 (frozen backbone):** Test accuracy reaches only 21.7% and 23.7% after 2 epochs. Pooled features from a COCO detection backbone, as captured here, separate these classes much less well than VGG19's frozen ImageNet features.
- A possible contributing factor (an observation, not tested in the notebook): YOLOv5 models are normally trained on inputs scaled to [0, 1] without ImageNet mean/std normalization. Feeding ImageNet-normalized tensors creates a distribution mismatch that would hurt a *frozen* backbone more than a fine-tuned one.
- **Stage 2 (partial unfreeze, LR 1e-4):** Accuracy jumps immediately (test 40–46% after one epoch) and keeps rising steadily, reaching 77–78% test accuracy.
- **Scope of unfreezing:** The code unfreezes `layers[-30:]` of the YOLOv5 module stack. The standard `yolov5s` model has 25 top-level modules, so this would unfreeze the **entire** network, not just "the last blocks" as the notebook text says. The notebook never prints the layer count or the trainable-parameter count after unfreezing, so this cannot be confirmed from its outputs. It is still worth checking.
- **Overfitting signal:** By the last epoch, training accuracy (≈92%) is 13–16 points above validation/test accuracy, and training loss (0.26–0.28) is far below validation loss (0.77–0.96). Validation metrics were still improving at epoch 8, so the model had not yet reached its best point, but the gap is growing.

### 4.3 Discrepancies between the notebook's written summary and its outputs

The closing "Results Summary" markdown cell contains several statements that the logged outputs do not support:

| Claim in notebook text | What the outputs show |
|---|---|
| YOLOv5 Stage 1 reached "around 30–40%" accuracy | Stage 1 val/test accuracy was **15–24%**. The 30–46% figures occur in the first epoch of **Stage 2** |
| YOLOv5 reached "approximately 76–77% on both splits" | Final test accuracy was **77.0% and 78.3%** |
| YOLOv5 required "additional preprocessing" | The YOLOv5 and VGG19 preprocessing pipelines are **identical** |
| YOLOv5 required "longer convergence time" | Both models were trained for **10 epochs** in total, and no wall-clock time was measured |
| VGG19 required "only a simple replacement of the final classification layer" | The final layer was replaced, but **all three FC layers** (6 trainable tensors) were trained, not just the new layer |
| VGG19's small train/val gap "indicates good generalization" | Train accuracy is *below* val accuracy because of dropout and augmentation during training. This points to under-fitting or regularization, not a generalization strength |

The table values (Section 3.1) and the conclusion that YOLOv5 ends with higher accuracy are correct.

### 4.4 Comparability caveats

The comparison is between two **training pipelines**, not two architectures under equal conditions:

- VGG19 never had any convolutional layers fine-tuned. YOLOv5 had most or all of its backbone fine-tuned in Stage 2.
- The learning-rate schedules differ (constant 1e-3 vs. 1e-3 → 1e-4).
- The number of trainable parameters differs widely between the setups.

YOLOv5's advantage may therefore come from **fine-tuning** rather than from the architecture itself.

---

## 5. Conclusions & Next Steps

### 5.1 Conclusions

1. Under the configurations tested, **YOLOv5s with staged fine-tuning outperformed head-only VGG19** by about 6 points of final test accuracy (77.7% vs. 71.4% mean), with lower test loss, on both random splits.
2. **VGG19's frozen features transfer much better** than YOLOv5s's frozen detection features (≈70% vs. ≈22% before any backbone tuning). VGG19 is the stronger choice when fine-tuning is not possible.
3. Results are **consistent across the two splits** (≤2-point spread), which supports the ranking. Two splits are still too few for formal significance claims.
4. Neither model had converged to its best possible result. VGG19 plateaued under a constrained setup, and YOLOv5 was still improving while starting to overfit.

### 5.2 Limitations

- Only **two runs per model**, and the PyTorch training seed is not fixed. The split seeds are fixed, but weight initialization, data order and augmentation are not, so runs are not exactly reproducible.
- Final metrics come from the **last epoch** rather than a validation-selected checkpoint. The test set was evaluated every epoch. It was not used for model selection, but repeatedly viewing test performance can still bias design decisions.
- The **official Oxford 102 split** was not used (it has 10 images per class for train and val), so the results cannot be compared directly with published benchmarks.
- Only top-1 accuracy and loss are reported. There are no per-class metrics, confusion matrix, top-5 accuracy or error analysis.
- The two models had unequal fine-tuning effort (see Section 4.4).
- Training time and compute cost were not measured, so efficiency claims cannot be supported.

### 5.3 Recommendations

1. **Make the comparison fair:** Add a VGG19 run that also fine-tunes its last convolutional blocks with a smaller learning rate, and/or a YOLOv5 run trained head-only for all 10 epochs.
2. **Use validation-based checkpointing / early stopping,** and report test accuracy only for the best-validation checkpoint.
3. **Check the YOLOv5 unfreeze count:** Print `len(layers)` and the trainable-parameter count after `unfreeze_last_yolo_layers` to confirm how much of the network is actually trained.
4. **Try YOLO-native input scaling** (`[0, 1]` without ImageNet normalization) for the YOLOv5 pipeline, especially for Stage 1.
5. **Address YOLOv5 overfitting** with stronger augmentation (random resized crop, color jitter), weight decay or label smoothing, and train longer, since validation accuracy was still rising.
6. **Address VGG19 under-fitting:** Train longer or with a learning-rate schedule, and consider lighter dropout. Use `RandomResizedCrop`/`CenterCrop` instead of a distorting square resize.
7. **Strengthen the evaluation:** Fix all random seeds, run ≥3 seeds or splits, report mean ± std, and add per-class accuracy, a confusion matrix and top-5 accuracy.
8. **Correct the written summary** in the notebook so that it matches the logged outputs (Section 4.3).
