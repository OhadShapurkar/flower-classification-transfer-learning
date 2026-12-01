"""Oxford 102 Flowers: download, random splits, transforms, datasets and dataloaders."""
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

BASE_URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def download_oxford102(data_dir: Path):
    """Download and extract the dataset if needed. Returns (image_paths, labels[1..102])."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    images_dir = data_dir / "jpg"
    tgz = data_dir / "102flowers.tgz"
    labels_mat = data_dir / "imagelabels.mat"

    if not tgz.exists():
        print("Downloading 102flowers.tgz ...")
        urllib.request.urlretrieve(f"{BASE_URL}/102flowers.tgz", tgz)
    if not labels_mat.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/imagelabels.mat", labels_mat)

    if not images_dir.exists() or not any(images_dir.glob("*.jpg")):
        with tarfile.open(tgz, "r:gz") as tar:
            if hasattr(tarfile, "data_filter"):  # Python 3.12+ / patched 3.8-3.11
                tar.extractall(path=data_dir, filter="data")
            else:
                tar.extractall(path=data_dir)

    labels = loadmat(labels_mat)["labels"].squeeze().astype(int)
    image_paths = sorted(images_dir.glob("image_*.jpg"))
    assert len(image_paths) == len(labels), "Mismatch between images and labels"
    return image_paths, labels


def make_random_split(labels_array: np.ndarray, seed: int):
    """Random 50% train / 25% val / 25% test split. Returns dict of index arrays."""
    rng = np.random.default_rng(seed)
    n = len(labels_array)
    all_idx = np.arange(n)
    rng.shuffle(all_idx)

    n_train = n // 2
    n_val = n // 4
    return {
        "seed": seed,
        "train_idx": all_idx[:n_train],
        "val_idx": all_idx[n_train:n_train + n_val],
        "test_idx": all_idx[n_train + n_val:],
    }


def build_transforms(img_size=224):
    """Train: resize + flip + rotation + ImageNet normalization. Eval: resize + normalization."""
    train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    evaluation = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train, evaluation


class Oxford102Dataset(Dataset):
    """Returns (image, label) pairs with labels mapped from 1..102 to 0..101."""

    def __init__(self, image_paths, labels, indices, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.indices = np.array(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        img = Image.open(self.image_paths[idx]).convert("RGB")
        y = int(self.labels[idx]) - 1
        if self.transform is not None:
            img = self.transform(img)
        return img, y


def build_dataloaders(image_paths, labels, split, img_size=224, batch_size=32,
                      num_workers=2, pin_memory=False):
    t_train, t_eval = build_transforms(img_size)
    ds_train = Oxford102Dataset(image_paths, labels, split["train_idx"], t_train)
    ds_val = Oxford102Dataset(image_paths, labels, split["val_idx"], t_eval)
    ds_test = Oxford102Dataset(image_paths, labels, split["test_idx"], t_eval)

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=pin_memory)

    return loader(ds_train, True), loader(ds_val, False), loader(ds_test, False)
