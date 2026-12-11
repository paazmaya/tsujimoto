"""Shared contracts, reproducibility, metrics, and run manifests."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


@dataclass
class ModelOutput:
    """Normalized output used by trainers and comparison metrics."""

    logits: Tensor
    embeddings: Tensor | None = None
    local_features: Tensor | None = None
    auxiliary_losses: dict[str, Tensor] = field(default_factory=dict)
    diagnostics: dict[str, Tensor] = field(default_factory=dict)


@dataclass
class EvaluationBatch:
    """Common classification batch, with optional trajectory and metadata."""

    images: Tensor
    labels: Tensor
    trajectories: Tensor | None = None
    trajectory_lengths: Tensor | None = None
    reference_images: Tensor | None = None
    structure_tokens: Tensor | None = None
    structure_mask: Tensor | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    loss_components: dict[str, float]
    classification: dict[str, float]


def seed_everything(seed: int) -> None:
    """Seed all supported Python and tensor RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def normalize_model_output(output: Any) -> ModelOutput:
    """Accept legacy tensors/tuples or the structured output contract."""
    if isinstance(output, ModelOutput):
        return output
    if isinstance(output, torch.Tensor):
        return ModelOutput(logits=output)
    if isinstance(output, Mapping):
        if "logits" not in output:
            raise ValueError("Structured model output must contain 'logits'")
        return ModelOutput(
            logits=output["logits"],
            embeddings=output.get("embeddings"),
            local_features=output.get("local_features"),
            auxiliary_losses=dict(output.get("auxiliary_losses", {})),
            diagnostics=dict(output.get("diagnostics", {})),
        )
    if isinstance(output, tuple) and len(output) == 2:
        logits, auxiliary = output
        return ModelOutput(logits=logits, auxiliary_losses={"auxiliary": auxiliary})
    raise TypeError(f"Unsupported model output type: {type(output)!r}")


def normalize_batch(batch: Any) -> EvaluationBatch:
    """Normalize legacy tuples and structured dataset batches."""
    if isinstance(batch, EvaluationBatch):
        return batch
    if isinstance(batch, Mapping):
        if "images" not in batch or "labels" not in batch:
            raise ValueError("Structured batches require 'images' and 'labels'")
        return EvaluationBatch(
            images=batch["images"],
            labels=batch["labels"],
            trajectories=batch.get("trajectories"),
            trajectory_lengths=batch.get("trajectory_lengths"),
            reference_images=batch.get("reference_images"),
            structure_tokens=batch.get("structure_tokens"),
            structure_mask=batch.get("structure_mask"),
            metadata=batch.get("metadata", {}),
        )
    if not isinstance(batch, (tuple, list)):
        raise TypeError(f"Unsupported batch type: {type(batch)!r}")
    if len(batch) == 2:
        return EvaluationBatch(images=batch[0], labels=batch[1])
    if len(batch) >= 4:
        return EvaluationBatch(
            images=batch[0],
            labels=batch[-1],
            trajectories=batch[1],
            trajectory_lengths=batch[2],
            metadata=batch[3] if len(batch) > 4 else {},
        )
    if len(batch) == 3:
        return EvaluationBatch(images=batch[0], labels=batch[2], trajectories=batch[1])
    raise ValueError(f"Unsupported batch arity: {len(batch)}")


def move_batch_to_device(batch: EvaluationBatch, device: str | torch.device) -> EvaluationBatch:
    destination = torch.device(device)
    return EvaluationBatch(
        images=batch.images.to(destination),
        labels=batch.labels.to(destination),
        trajectories=(
            batch.trajectories.to(destination) if batch.trajectories is not None else None
        ),
        trajectory_lengths=(
            batch.trajectory_lengths.to(destination)
            if batch.trajectory_lengths is not None
            else None
        ),
        reference_images=(
            batch.reference_images.to(destination)
            if batch.reference_images is not None
            else None
        ),
        structure_tokens=(
            batch.structure_tokens.to(destination)
            if batch.structure_tokens is not None
            else None
        ),
        structure_mask=(
            batch.structure_mask.to(destination)
            if batch.structure_mask is not None
            else None
        ),
        metadata=batch.metadata,
    )


class ClassificationMetrics:
    """Online Top-K and macro classification metrics without an extra dependency."""

    def __init__(self, num_classes: int, top_k: tuple[int, ...] = (1, 5)) -> None:
        self.num_classes = num_classes
        self.top_k = tuple(sorted({max(1, k) for k in top_k if k <= num_classes}))
        self.correct: dict[int, int] = dict.fromkeys(self.top_k, 0)
        self.true_positive = torch.zeros(num_classes, dtype=torch.long)
        self.predicted_positive = torch.zeros(num_classes, dtype=torch.long)
        self.actual_positive = torch.zeros(num_classes, dtype=torch.long)
        self.total = 0

    def update(self, logits: Tensor, labels: Tensor) -> None:
        detached_logits = logits.detach().cpu()
        detached_labels = labels.detach().cpu().long()
        max_k = max(self.top_k)
        top_predictions = detached_logits.topk(max_k, dim=1).indices
        for k in self.top_k:
            self.correct[k] += int(
                (top_predictions[:, :k] == detached_labels.unsqueeze(1)).any(dim=1).sum().item()
            )
        predictions = top_predictions[:, 0]
        self.true_positive += torch.bincount(
            detached_labels[predictions == detached_labels],
            minlength=self.num_classes,
        )
        self.predicted_positive += torch.bincount(
            predictions, minlength=self.num_classes
        )
        self.actual_positive += torch.bincount(
            detached_labels, minlength=self.num_classes
        )
        self.total += detached_labels.numel()

    def compute(self) -> dict[str, float]:
        if self.total == 0:
            raise ValueError("Cannot compute metrics without samples")
        present = self.actual_positive > 0
        recall = torch.where(
            present, self.true_positive / self.actual_positive.clamp_min(1), torch.zeros_like(
                self.true_positive, dtype=torch.float64
            )
        )
        precision = self.true_positive / self.predicted_positive.clamp_min(1)
        f1 = torch.where(
            precision + recall > 0,
            2 * precision * recall / (precision + recall).clamp_min(1e-12),
            torch.zeros_like(recall),
        )
        metrics = {f"top_{k}_accuracy": self.correct[k] / self.total for k in self.top_k}
        metrics.update(
            {
                "macro_recall": recall[present].mean().item(),
                "macro_f1": f1[present].mean().item(),
                "samples": float(self.total),
                "classes_present": float(present.sum().item()),
            }
        )
        return metrics

    def per_class(self) -> dict[str, list[float]]:
        recall = self.true_positive / self.actual_positive.clamp_min(1)
        return {
            "support": self.actual_positive.tolist(),
            "true_positive": self.true_positive.tolist(),
            "recall": recall.tolist(),
        }


class ComponentLoss:
    """Cross-entropy plus named auxiliary objectives."""

    def __init__(self) -> None:
        self.classification = nn.CrossEntropyLoss()

    def __call__(
        self,
        output: ModelOutput,
        labels: Tensor,
        auxiliary_weights: Mapping[str, float] | None = None,
    ) -> tuple[Tensor, dict[str, float]]:
        components = {"classification": self.classification(output.logits, labels)}
        weights = auxiliary_weights or {}
        for name, value in output.auxiliary_losses.items():
            components[name] = value
        total = torch.zeros_like(components["classification"])
        for name, value in components.items():
            total = total + value * float(weights.get(name, 1.0))
        return total, {name: value.detach().item() for name, value in components.items()}


def file_fingerprint(path: str | Path) -> str:
    """Hash a small local resource so experiment provenance is reproducible."""
    resource = Path(path)
    digest = hashlib.sha256()
    with resource.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_run_manifest(
    config: Any,
    *,
    dataset_name: str,
    split_fingerprint: str,
    device: str | torch.device,
) -> dict[str, Any]:
    """Capture enough immutable context to compare and rerun an experiment."""
    try:
        git_executable = shutil.which("git")
        if git_executable is None:
            raise FileNotFoundError("git")
        revision = (
            subprocess.check_output(  # noqa: S603 - executable is resolved by shutil.which
                [git_executable, "rev-parse", "HEAD"],
                cwd=Path(__file__).parents[2],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision = None
    serialized_config = config.model_dump(mode="json") if hasattr(config, "model_dump") else config
    resources = {}
    for resource_name in ("structure_path", "class_mapping_path"):
        resource = getattr(config, resource_name, "")
        if resource:
            resources[resource_name] = {
                "path": str(resource),
                "sha256": file_fingerprint(resource),
            }
    for index, font_path in enumerate(getattr(config, "font_paths", ())):
        resources[f"font_{index}"] = {
            "path": str(font_path),
            "sha256": file_fingerprint(font_path),
        }
    return {
        "schema_version": 1,
        "dataset": dataset_name,
        "split_fingerprint": split_fingerprint,
        "config": serialized_config,
        "device": str(device),
        "git_revision": revision,
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "platform": platform.platform(),
        "enhancements": list(getattr(config, "enabled_enhancements", ())),
        "resources": resources,
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }


def write_json(path: str | Path, value: Any) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, default=str)
    return output
