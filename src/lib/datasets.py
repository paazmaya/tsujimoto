"""Dataset classes and deterministic ETL/research data loaders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class KanjiDataset(Dataset):
    """Map-style dataset accepting images, records, or image/label tuples."""

    def __init__(self, samples: Sequence[Any], image_size: int | None = None) -> None:
        self.samples = samples
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        metadata = None
        if isinstance(sample, Mapping):
            image = sample["image"]
            label = sample["label"]
            metadata = sample.get("metadata")
        elif isinstance(sample, tuple) and len(sample) >= 2:
            image, label = sample[:2]
        else:
            raise TypeError(f"Unsupported sample type at index {index}: {type(sample)!r}")

        tensor = _image_to_tensor(image, self.image_size)
        if metadata is None:
            return tensor, torch.as_tensor(label, dtype=torch.long)
        return tensor, torch.as_tensor(label, dtype=torch.long), metadata


class ResearchDataset(KanjiDataset):
    """Dataset backed by flattened NumPy arrays."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        image_size: int = 64,
        trajectories: np.ndarray | None = None,
        trajectory_lengths: np.ndarray | None = None,
    ) -> None:
        self.images = np.asarray(images)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.trajectories = trajectories
        self.trajectory_lengths = trajectory_lengths
        if len(self.images) != len(self.labels):
            raise ValueError("images and labels must contain the same number of samples")
        super().__init__(list(range(len(self.labels))), image_size=image_size)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = _array_to_tensor(self.images[index], self.image_size)
        label = torch.tensor(self.labels[index], dtype=torch.long)
        if self.trajectories is None:
            return image, label
        if self.trajectory_lengths is None:
            raise ValueError("trajectory_lengths are required when trajectories are present")
        return {
            "images": image,
            "labels": label,
            "trajectories": torch.as_tensor(self.trajectories[index], dtype=torch.float32),
            "trajectory_lengths": torch.tensor(
                self.trajectory_lengths[index], dtype=torch.long
            ),
        }


def create_synthetic_kanji_dataset(
    num_samples: int = 1000,
    num_classes: int = 10,
    image_size: int = 64,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Create small reproducible image records for tests and smoke runs."""
    rng = np.random.default_rng(seed)
    samples = []
    for sample_index in range(num_samples):
        image = rng.integers(0, 256, (image_size, image_size), dtype=np.uint8)
        samples.append({"image": Image.fromarray(image), "label": sample_index % num_classes})
    train_end = int(num_samples * 0.7)
    validation_end = train_end + int(num_samples * 0.15)
    return {
        "train": samples[:train_end],
        "validation": samples[train_end:validation_end],
        "test": samples[validation_end:],
    }


class _ChunkDatasetLoader:
    def __init__(
        self,
        dataset_name: str,
        data_dir: str | Path,
        image_size: int = 64,
        num_workers: int = 0,
        seed: int = 42,
    ) -> None:
        self.dataset_name = dataset_name
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.num_workers = num_workers
        self.seed = seed
        self.num_classes: int | None = None

    def load_dataset(self) -> dict[str, np.ndarray]:
        candidates = [
            self.data_dir / self.dataset_name,
            self.data_dir,
        ]
        dataset_dir = next((path for path in candidates if path.exists()), None)
        if dataset_dir is None:
            raise FileNotFoundError(f"Dataset not found: {self.dataset_name} in {self.data_dir}")

        chunk_files = sorted(dataset_dir.glob("*.npz"))
        if not chunk_files:
            raise FileNotFoundError(f"No .npz chunks found in {dataset_dir}")

        arrays_x: list[np.ndarray] = []
        arrays_y: list[np.ndarray] = []
        for chunk_file in chunk_files:
            with np.load(chunk_file, allow_pickle=False) as chunk:
                arrays_x.append(np.asarray(chunk["X"]))
                arrays_y.append(np.asarray(chunk["y"]))
        x = np.concatenate(arrays_x)
        y = np.concatenate(arrays_y)
        self.num_classes = int(np.unique(y).size)
        result: dict[str, np.ndarray] = {"X": x, "y": y}
        trajectory_chunks = []
        length_chunks = []
        for chunk_file in chunk_files:
            with np.load(chunk_file, allow_pickle=False) as chunk:
                if "trajectories" in chunk and "trajectory_lengths" in chunk:
                    trajectory_chunks.append(np.asarray(chunk["trajectories"]))
                    length_chunks.append(np.asarray(chunk["trajectory_lengths"]))
        if trajectory_chunks:
            max_points = max(item.shape[1] for item in trajectory_chunks)
            padded = [
                np.pad(
                    item,
                    ((0, 0), (0, max_points - item.shape[1]), (0, 0)),
                )
                for item in trajectory_chunks
            ]
            result["trajectories"] = np.concatenate(padded)
            result["trajectory_lengths"] = np.concatenate(length_chunks)
        return result

    def get_dataloader(
        self,
        split: str = "train",
        batch_size: int = 32,
        shuffle: bool | None = None,
    ) -> DataLoader:
        data = self.load_dataset()
        indices = np.arange(len(data["y"]))
        generator = np.random.default_rng(self.seed)
        generator.shuffle(indices)
        train_end = int(len(indices) * 0.8)
        test_start = int(len(indices) * 0.8)
        split_alias = "train" if split in {"train", "training"} else split
        if split_alias == "train":
            selected = indices[:train_end]
        elif split_alias in {"test", "validation", "val"}:
            selected = indices[test_start:]
        else:
            raise ValueError(f"Unknown split: {split}")
        dataset = ResearchDataset(
            data["X"][selected],
            data["y"][selected],
            image_size=self.image_size,
            trajectories=(
                data["trajectories"][selected] if "trajectories" in data else None
            ),
            trajectory_lengths=(
                data["trajectory_lengths"][selected]
                if "trajectory_lengths" in data
                else None
            ),
        )
        if shuffle is None:
            shuffle = split_alias == "train"
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            generator=torch.Generator().manual_seed(self.seed),
        )


class KanjiDatasetLoader(_ChunkDatasetLoader):
    """Loader for prepared ETL chunks."""

    def __init__(
        self,
        dataset_name: str,
        cache_dir: str | Path = "dataset",
        image_size: int = 64,
        num_workers: int = 0,
        offline: bool = True,
        seed: int = 42,
    ) -> None:
        del offline
        super().__init__(dataset_name, cache_dir, image_size, num_workers, seed)


class ResearchDatasetLoader(_ChunkDatasetLoader):
    """Loader for research datasets prepared in the standard chunk format."""

    def __init__(
        self,
        dataset_name: str,
        data_dir: str | Path = "data/research_datasets",
        image_size: int = 64,
        num_workers: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__(dataset_name, data_dir, image_size, num_workers, seed)


def create_dataset_loader(dataset_name: str, data_dir: str, **kwargs):
    """Compatibility helper selecting ETL or research loading."""
    from .dataset_router import DatasetRouter

    return DatasetRouter().create_loader(dataset_name, data_dir, **kwargs)


def load_chunked_dataset(dataset_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load and concatenate all standard X/y NPZ chunks in a dataset directory."""
    chunks = sorted(Path(dataset_dir).glob("*.npz"))
    if not chunks:
        raise FileNotFoundError(f"No NPZ chunks found in {dataset_dir}")
    x_values: list[np.ndarray] = []
    y_values: list[np.ndarray] = []
    for chunk_path in chunks:
        with np.load(chunk_path, allow_pickle=False) as chunk:
            if "X" not in chunk or "y" not in chunk:
                raise ValueError(f"Chunk is missing X/y arrays: {chunk_path}")
            x_values.append(np.asarray(chunk["X"]))
            y_values.append(np.asarray(chunk["y"]))
    return np.concatenate(x_values), np.concatenate(y_values)


def _image_to_tensor(image: Any, image_size: int | None) -> torch.Tensor:
    if isinstance(image, torch.Tensor):
        tensor = image.float()
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 3:
            raise ValueError(f"Expected image tensor with 2 or 3 dimensions, got {tensor.shape}")
    else:
        if isinstance(image, Image.Image):
            array = np.asarray(image)
        else:
            array = np.asarray(image)
        tensor = _array_to_tensor(array, image_size)

    if image_size is not None and tensor.shape[-2:] != (image_size, image_size):
        tensor = torch.nn.functional.interpolate(
            tensor.unsqueeze(0), size=(image_size, image_size), mode="bilinear"
        ).squeeze(0)
    if tensor.max() > 1.0:
        tensor = tensor / 255.0
    return tensor


def _array_to_tensor(array: np.ndarray, image_size: int | None) -> torch.Tensor:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim == 1:
        side = int(np.sqrt(value.size))
        if side * side != value.size:
            raise ValueError(f"Flattened image length {value.size} is not a square")
        value = value.reshape(side, side)
    if value.ndim == 3 and value.shape[-1] in {1, 3}:
        value = np.moveaxis(value, -1, 0)
    elif value.ndim == 2:
        value = value[None, ...]
    if value.ndim != 3:
        raise ValueError(f"Expected image with 2 or 3 dimensions, got {value.shape}")
    return _image_to_tensor(torch.from_numpy(value), image_size)

