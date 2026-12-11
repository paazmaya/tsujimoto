"""Japanese clean-font rendering and feature-alignment objectives."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence, Sized
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor
from torch.utils.data import Dataset

from .datasets import _image_to_tensor
from .experiment_runtime import ModelOutput


class MMDLoss(nn.Module):
    """Biased Gaussian-kernel maximum mean discrepancy."""

    def __init__(self, kernel_multipliers: Sequence[float] = (0.5, 1.0, 2.0)) -> None:
        super().__init__()
        if not kernel_multipliers:
            raise ValueError("At least one kernel multiplier is required")
        self.kernel_multipliers = tuple(kernel_multipliers)

    def forward(self, source: Tensor, target: Tensor) -> Tensor:
        if source.shape != target.shape:
            raise ValueError("MMD source and target feature shapes must match")
        source = source.flatten(1)
        target = target.flatten(1)
        distance = torch.cdist(torch.cat((source, target), dim=0), torch.cat((source, target), dim=0))
        nonzero = distance[distance > 0]
        base_scale = nonzero.median() if nonzero.numel() else source.new_tensor(1.0)
        kernels = [
            torch.exp(-distance / (multiplier * base_scale.clamp_min(1e-6)))
            for multiplier in self.kernel_multipliers
        ]
        kernel = torch.stack(kernels).mean(dim=0)
        count = source.shape[0]
        xx = kernel[:count, :count].mean()
        yy = kernel[count:, count:].mean()
        xy = kernel[:count, count:].mean()
        return (xx + yy - 2 * xy).clamp_min(0.0)


class FontRenderer(nn.Module):
    """Render labels with an explicitly supplied font and cache repeated glyphs."""

    def __init__(
        self,
        font_path: str | Path,
        class_to_character: Mapping[int, str],
        image_size: int = 64,
        padding: int = 5,
    ) -> None:
        super().__init__()
        self.font_path = Path(font_path)
        if not self.font_path.is_file():
            raise FileNotFoundError(f"Font file not found: {self.font_path}")
        self.class_to_character = dict(class_to_character)
        self.image_size = image_size
        self.padding = padding
        self.font = ImageFont.truetype(
            str(self.font_path),
            max(image_size - 2 * padding, 1),
        )
        self._cache: dict[str, Tensor] = {}

    @torch.no_grad()
    def render(self, label: int) -> Tensor:
        character = self.class_to_character.get(int(label))
        if character is None:
            raise KeyError(f"No character mapping for class {label}")
        if character not in self._cache:
            image = Image.new("L", (self.image_size, self.image_size), color=255)
            draw = ImageDraw.Draw(image)
            bounds = draw.textbbox((0, 0), character, font=self.font)
            x = (self.image_size - (bounds[2] - bounds[0])) / 2 - bounds[0]
            y = (self.image_size - (bounds[3] - bounds[1])) / 2 - bounds[1]
            draw.text((x, y), character, font=self.font, fill=0)
            self._cache[character] = _image_to_tensor(image, self.image_size)
        return self._cache[character].clone()


class FontReferenceDataset(Dataset):
    """Pair classification images with deterministic clean-font renderings."""

    def __init__(self, dataset: Dataset, renderer: FontRenderer) -> None:
        self.dataset = dataset
        self.renderer = renderer

    def __len__(self) -> int:
        return len(cast(Sized, self.dataset))

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.dataset[index]
        if not isinstance(item, tuple) or len(item) < 2:
            raise TypeError("Font alignment expects a dataset returning (image, label)")
        image, label = item[:2]
        return {
            "images": image,
            "reference_images": self.renderer.render(int(label)),
            "labels": label,
        }


class FontAlignmentClassifier(nn.Module):
    """Add feature MMD against clean fonts without changing classifier logits."""

    expects_evaluation_batch = True

    def __init__(self, model: nn.Module, loss_weight: float = 0.1) -> None:
        super().__init__()
        self.model = model
        self.loss_weight = loss_weight
        self.mmd = MMDLoss()
        if not hasattr(model, "forward_features"):
            raise TypeError("Font alignment requires a model with forward_features()")

    def forward(self, batch) -> ModelOutput:
        logits = self.model(batch.images)
        if batch.reference_images is None:
            return ModelOutput(logits=logits)
        features = self._features(self._project_features(batch.images))
        reference_features = self._features(
            self._project_features(batch.reference_images)
        )
        return ModelOutput(
            logits=logits,
            embeddings=features,
            auxiliary_losses={
                "font_mmd": self.mmd(features, reference_features) * self.loss_weight
            },
            diagnostics={"font_mmd_raw": self.mmd(features, reference_features)},
        )

    def _project_features(self, images: Tensor) -> Tensor:
        method = getattr(self.model, "forward_features", None)
        if not callable(method):
            raise TypeError("Font alignment requires forward_features()")
        return cast(Callable[[Tensor], Tensor], method)(images)

    @staticmethod
    def _features(value: Tensor) -> Tensor:
        return F.normalize(value.flatten(1), dim=1)
