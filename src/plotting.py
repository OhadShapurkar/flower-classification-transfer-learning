"""Accuracy and Cross-Entropy loss curves across epochs."""
from pathlib import Path

import matplotlib.pyplot as plt


def plot_history(history, title_prefix="", save_path=None, show=False):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    for split in ("train", "val", "test"):
        if f"{split}_acc" in history:
            ax1.plot(epochs, history[f"{split}_acc"], label=split)
            ax2.plot(epochs, history[f"{split}_loss"], label=split)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"{title_prefix} Accuracy")
    ax1.legend()

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.set_title(f"{title_prefix} Cross-Entropy Loss")
    ax2.legend()

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=100)
    if show:
        plt.show()
    plt.close(fig)
