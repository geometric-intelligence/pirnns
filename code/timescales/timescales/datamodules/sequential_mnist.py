"""Row-sequential MNIST with centered one-hot regression targets.

Each 28 x 28 image is presented as 28 row vectors.  The digit target is
repeated across time for a uniform sequence-task interface, while the RNN
trainer evaluates MSE and classification accuracy only at the final step.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


MNIST_NPZ_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def ensure_mnist_npz(data_dir: str | Path, download: bool = True) -> Path:
    """Return a local MNIST NPZ, downloading the canonical Keras copy if needed."""
    root = Path(data_dir).expanduser()
    path = root / "mnist.npz"
    if path.is_file():
        return path
    if not download:
        raise FileNotFoundError(f"MNIST data not found at {path}")
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / "mnist.npz.part"
    urllib.request.urlretrieve(MNIST_NPZ_URL, temporary)
    os.replace(temporary, path)
    return path


def load_mnist_arrays(
    data_dir: str | Path,
    download: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = ensure_mnist_npz(data_dir, download=download)
    with np.load(path) as data:
        return (
            data["x_train"].copy(),
            data["y_train"].astype(np.int64, copy=True),
            data["x_test"].copy(),
            data["y_test"].astype(np.int64, copy=True),
        )


def centered_one_hot(labels: np.ndarray, n_classes: int = 10) -> np.ndarray:
    targets = np.eye(n_classes, dtype=np.float32)[labels]
    return targets - 1.0 / n_classes


class RowSequentialMNISTDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        mean: float,
        std: float,
        center_targets: bool = True,
    ) -> None:
        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError("images must have shape (n_examples, 28, 28)")
        if labels.shape != (images.shape[0],):
            raise ValueError("labels must have shape (n_examples,)")
        self.images = images
        self.labels = labels
        self.mean = float(mean)
        self.std = float(std)
        self.center_targets = bool(center_targets)

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, index: int):
        sequence = self.images[index].astype(np.float32) / 255.0
        sequence = (sequence - self.mean) / self.std
        label = int(self.labels[index])
        target = np.eye(10, dtype=np.float32)[label]
        if self.center_targets:
            target = target - 0.1
        targets = np.broadcast_to(target, (28, 10)).copy()
        return (
            torch.from_numpy(sequence),
            torch.tensor(label, dtype=torch.long),
            torch.from_numpy(targets),
        )


class SequentialMNISTDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_dir: str | Path = "~/.cache/timescales/mnist",
        batch_size: int = 256,
        num_workers: int = 4,
        data_seed: int = 0,
        train_subset: int | None = None,
        val_subset: int | None = None,
        center_targets: bool = True,
        download: bool = True,
    ) -> None:
        super().__init__()
        self.data_dir = str(data_dir)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.data_seed = int(data_seed)
        self.train_subset = train_subset
        self.val_subset = val_subset
        self.center_targets = bool(center_targets)
        self.download = bool(download)
        self.num_time_steps = 28
        self.input_mean: float | None = None
        self.input_std: float | None = None

    def prepare_data(self) -> None:
        ensure_mnist_npz(self.data_dir, download=self.download)

    @staticmethod
    def _subsample(
        images: np.ndarray,
        labels: np.ndarray,
        count: int | None,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if count is None or count >= len(images):
            return images, labels
        if count <= 0:
            raise ValueError("subset sizes must be positive")
        rng = np.random.RandomState(seed)
        indices = rng.choice(len(images), size=count, replace=False)
        return images[indices], labels[indices]

    def setup(self, stage=None) -> None:
        x_train, y_train, x_test, y_test = load_mnist_arrays(
            self.data_dir, download=self.download
        )
        # Statistics are always fitted on the complete official training split,
        # before any optional proof-of-life subsampling.
        train_float = x_train.astype(np.float64) / 255.0
        self.input_mean = float(train_float.mean())
        self.input_std = float(train_float.std())
        if self.input_std <= 0.0:
            raise RuntimeError("MNIST training pixels have zero variance")

        x_train, y_train = self._subsample(
            x_train, y_train, self.train_subset, self.data_seed
        )
        x_test, y_test = self._subsample(
            x_test, y_test, self.val_subset, self.data_seed + 1
        )
        self.train_dataset = RowSequentialMNISTDataset(
            x_train,
            y_train,
            mean=self.input_mean,
            std=self.input_std,
            center_targets=self.center_targets,
        )
        self.val_dataset = RowSequentialMNISTDataset(
            x_test,
            y_test,
            mean=self.input_mean,
            std=self.input_std,
            center_targets=self.center_targets,
        )

    def train_dataloader(self) -> DataLoader:
        generator = torch.Generator().manual_seed(self.data_seed)
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            generator=generator,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    @property
    def input_size(self) -> int:
        return 28

    @property
    def output_size(self) -> int:
        return 10

    def analysis_metadata(self) -> dict:
        return {
            "sequence_mode": "rows",
            "num_time_steps": 28,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "center_targets": self.center_targets,
            "input_mean": self.input_mean,
            "input_std": self.input_std,
            "data_seed": self.data_seed,
            "train_subset": self.train_subset,
            "val_subset": self.val_subset,
        }
