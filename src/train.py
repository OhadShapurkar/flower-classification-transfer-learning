"""Train and evaluate VGG19 and YOLOv5 on two random splits of Oxford 102 Flowers.

Usage:
    python src/train.py [--data-dir data/oxford102] [--results-dir results]
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from data import build_dataloaders, download_oxford102, make_random_split
from models import YOLOv5Classifier, build_vgg19_model, unfreeze_last_yolo_layers
from plotting import plot_history

NUM_CLASSES = 102
SEEDS = {"Split 1": 123, "Split 2": 456}
BATCH_SIZE = 32
IMG_SIZE = 224

EPOCHS_VGG, LR_VGG = 10, 1e-3
EPOCHS_YOLO_STAGE1, LR_YOLO_STAGE1 = 2, 1e-3
EPOCHS_YOLO_STAGE2, LR_YOLO_STAGE2 = 8, 1e-4
YOLO_UNFREEZE_LAST = 30

CRITERION = nn.CrossEntropyLoss()


def _run_epoch(model, dataloader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in dataloader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = CRITERION(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_n += x.size(0)
    return {"loss": total_loss / total_n, "acc": total_correct / total_n}


def train_model(model, dl_train, dl_val, dl_test, epochs, lr, device, history=None):
    """Adam on trainable params; logs train/val/test accuracy and loss every epoch."""
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    history = history or {f"{s}_{m}": [] for s in ("train", "val", "test") for m in ("loss", "acc")}

    for epoch in range(1, epochs + 1):
        metrics = {
            "train": _run_epoch(model, dl_train, device, optimizer),
            "val": _run_epoch(model, dl_val, device),
            "test": _run_epoch(model, dl_test, device),  # reported for analysis only
        }
        for s, m in metrics.items():
            history[f"{s}_loss"].append(m["loss"])
            history[f"{s}_acc"].append(m["acc"])
        print(f"Epoch {epoch:02d}/{epochs} | " + " | ".join(
            f"{s}: acc={m['acc']:.3f}, loss={m['loss']:.3f}" for s, m in metrics.items()))
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/oxford102")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    os.environ["YOLOv5_VERBOSE"] = "False"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(args.results_dir)

    image_paths, labels = download_oxford102(Path(args.data_dir))
    print(f"Images: {len(image_paths)} | Device: {device}")

    rows = []
    for split_name, seed in SEEDS.items():
        split = make_random_split(labels, seed)
        dls = build_dataloaders(image_paths, labels, split, IMG_SIZE, BATCH_SIZE,
                                args.num_workers, pin_memory=device.type == "cuda")
        tag = split_name.lower().replace(" ", "")

        print(f"\n===== VGG19 - {split_name} =====")
        vgg = build_vgg19_model(NUM_CLASSES).to(device)
        hist_vgg = train_model(vgg, *dls, EPOCHS_VGG, LR_VGG, device)
        plot_history(hist_vgg, f"VGG19 ({split_name})", results_dir / f"vgg19_{tag}_curves.png")
        rows.append(["VGG19", split_name, hist_vgg["test_acc"][-1], hist_vgg["test_loss"][-1]])

        print(f"\n===== YOLOv5 - {split_name} =====")
        yolo = YOLOv5Classifier(NUM_CLASSES, "yolov5s", pretrained=True, freeze_backbone=True).to(device)
        yolo.init_head(IMG_SIZE, device)
        hist_yolo = train_model(yolo, *dls, EPOCHS_YOLO_STAGE1, LR_YOLO_STAGE1, device)  # head only
        unfreeze_last_yolo_layers(yolo, n_last=YOLO_UNFREEZE_LAST)
        hist_yolo = train_model(yolo, *dls, EPOCHS_YOLO_STAGE2, LR_YOLO_STAGE2, device, hist_yolo)
        plot_history(hist_yolo, f"YOLOv5 ({split_name})", results_dir / f"yolov5_{tag}_curves.png")
        rows.append(["YOLOv5", split_name, hist_yolo["test_acc"][-1], hist_yolo["test_loss"][-1]])

    df = pd.DataFrame(rows, columns=["Model", "Split", "Final Test Accuracy", "Final Test Loss"])
    df.to_csv(results_dir / "summary.csv", index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()
