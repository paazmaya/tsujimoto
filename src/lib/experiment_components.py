"""Composable research enhancements for the shared training runtime."""

from __future__ import annotations

from collections.abc import Callable, Sequence, Sized
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor
from torch.utils.data import Dataset

from .character_structure import CharacterStructureProvider
from .degradation import DegradationPipeline, create_degradation_pipeline
from .experiment_runtime import EvaluationBatch, ModelOutput
from .font_alignment import FontRenderer, MMDLoss
from .granular_encoders import EntropyAwareStructuralEncoder
from .hierarchical_retrieval import (
    MarginGatedVerification,
    RadicalVerifier,
)


def _feature_projection(model: nn.Module, images: Tensor) -> Tensor:
    method = getattr(model, "forward_features", None)
    if not callable(method):
        raise TypeError(f"{type(model).__name__} does not expose forward_features()")
    return cast(Callable[[Tensor], Tensor], method)(images)


class EnhancedDataset(Dataset):
    """Add only the optional resources requested by an experiment."""

    def __init__(
        self,
        dataset: Dataset,
        renderer: FontRenderer | None = None,
        structure: CharacterStructureProvider | None = None,
        max_structure_length: int | None = None,
    ) -> None:
        self.dataset = dataset
        self.renderer = renderer
        self.structure = structure
        self.max_structure_length = max_structure_length
        if self.max_structure_length is None and self.structure is not None:
            self.max_structure_length = max(
                len(sequence) for sequence in self.structure.characters.values()
            )

    def __len__(self) -> int:
        return len(cast(Sized, self.dataset))

    def __getitem__(self, index: int) -> dict[str, Any]:
        raw = self.dataset[index]
        if isinstance(raw, dict):
            sample = dict(raw)
            sample.setdefault("images", sample.get("image"))
            sample.setdefault("labels", sample.get("label"))
        elif isinstance(raw, tuple) and len(raw) == 2:
            sample = {"images": raw[0], "labels": raw[1]}
        else:
            raise TypeError("Expected a dataset item containing an image and label")
        class_id = int(sample["labels"])
        if self.renderer is not None:
            sample["reference_images"] = self.renderer.render(class_id)
        if self.structure is not None:
            tokens, mask = self.structure.encode_classes(
                torch.tensor([class_id]), self.max_structure_length
            )
            sample["structure_tokens"] = tokens[0]
            sample["structure_mask"] = mask[0]
        return sample


class DegradationClassifier(nn.Module):
    """Apply configured degradation during training and preserve clean inference."""

    expects_evaluation_batch = True

    def __init__(self, model: nn.Module, pipeline: DegradationPipeline) -> None:
        super().__init__()
        self.model = model
        self.pipeline = pipeline

    def forward(self, batch: EvaluationBatch) -> ModelOutput:
        images = self.pipeline(batch.images) if self.training else batch.images
        return ModelOutput(logits=self.model(images), diagnostics={"seal_training": images})


class StructureEnhancedClassifier(nn.Module):
    """Fuse entropy-aware structure and optionally verify ambiguous Top-K results."""

    expects_evaluation_batch = True
    all_structure_tokens: Tensor
    all_structure_masks: Tensor

    def __init__(
        self,
        model: nn.Module,
        structure: CharacterStructureProvider,
        num_classes: int,
        enable_entropy: bool = True,
        enable_radical_verification: bool = False,
        top_k: int = 20,
        margin_threshold: float = 0.05,
    ) -> None:
        super().__init__()
        if not hasattr(model, "forward_features"):
            raise TypeError("Structure enhancement requires forward_features()")
        self.model = model
        self.structure = structure
        self.enable_entropy = enable_entropy
        self.enable_radical_verification = enable_radical_verification
        self.top_k = min(top_k, num_classes)
        self.feature_dim = self._infer_feature_dim(model)
        self.entropy_encoder = (
            EntropyAwareStructuralEncoder(
                structure.vocab_size,
                self.feature_dim,
                structure.token_frequencies(),
            )
            if enable_entropy
            else None
        )
        self.structural_classifier = (
            nn.Linear(self.feature_dim, num_classes) if self.entropy_encoder is not None else None
        )
        self.verifier = (
            MarginGatedVerification(
                RadicalVerifier(structure.vocab_size, self.feature_dim, self.feature_dim),
                margin_threshold,
            )
            if enable_radical_verification
            else None
        )
        all_tokens, all_masks = structure.encode_classes(torch.arange(num_classes))
        self.register_buffer("all_structure_tokens", all_tokens)
        self.register_buffer("all_structure_masks", all_masks)

    @staticmethod
    def _infer_feature_dim(model: nn.Module) -> int:
        classifier = getattr(model, "classifier", None)
        if isinstance(classifier, nn.Linear):
            return classifier.in_features
        fc2 = getattr(model, "fc2", None)
        if isinstance(fc2, nn.Linear):
            return fc2.in_features
        raise TypeError("Cannot infer feature dimension from model classifier")

    def forward(self, batch: EvaluationBatch) -> ModelOutput:
        if batch.structure_tokens is None or batch.structure_mask is None:
            raise ValueError("Structure enhancement requires structure tokens in the batch")
        features = _feature_projection(self.model, batch.images).flatten(1)
        logits = self.model(batch.images)
        diagnostics: dict[str, Tensor] = {}
        if self.entropy_encoder is not None and self.structural_classifier is not None:
            structural = self.entropy_encoder(batch.structure_tokens, batch.structure_mask)
            logits = logits + self.structural_classifier(structural["embedding"])
            diagnostics["mean_structure_prior"] = structural["token_prior"].mean()
        if not self.training and self.verifier is not None:
            scores, indices = F.log_softmax(logits, dim=1).topk(self.top_k, dim=1)
            all_tokens = self.all_structure_tokens
            all_masks = self.all_structure_masks
            candidate_tokens = all_tokens[indices]
            candidate_masks = all_masks[indices]
            verified = self.verifier(
                scores,
                features.unsqueeze(1),
                candidate_tokens,
                candidate_masks,
            )
            updated = logits.clone()
            updated.scatter_(1, indices, verified * logits.shape[1] ** 0.25)
            logits = updated
        return ModelOutput(logits=logits, embeddings=features, diagnostics=diagnostics)


class CompositeResearchClassifier(nn.Module):
    """Combine any image-based research enhancements through one forward pass."""

    expects_evaluation_batch = True

    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        degradation: DegradationPipeline | None = None,
        font_alignment_weight: float = 0.0,
        structure: CharacterStructureProvider | None = None,
        entropy_structure: bool = False,
        radical_verification: bool = False,
        top_k: int = 20,
        margin_threshold: float = 0.05,
    ) -> None:
        super().__init__()
        self.model = model
        self.degradation = degradation
        self.font_alignment_weight = font_alignment_weight
        self.structure_classifier = (
            StructureEnhancedClassifier(
                model,
                structure,
                num_classes,
                enable_entropy=entropy_structure,
                enable_radical_verification=radical_verification,
                top_k=top_k,
                margin_threshold=margin_threshold,
            )
            if structure is not None and (entropy_structure or radical_verification)
            else None
        )
        self.mmd = MMDLoss() if font_alignment_weight > 0 else None
        if font_alignment_weight > 0 and not hasattr(model, "forward_features"):
            raise TypeError("Font alignment requires a model with forward_features()")

    def forward(self, batch: EvaluationBatch) -> ModelOutput:
        images = (
            self.degradation(batch.images)
            if self.training and self.degradation is not None
            else batch.images
        )
        enhanced_batch = EvaluationBatch(
            images=images,
            labels=batch.labels,
            structure_tokens=batch.structure_tokens,
            structure_mask=batch.structure_mask,
            trajectories=batch.trajectories,
            trajectory_lengths=batch.trajectory_lengths,
            metadata=batch.metadata,
        )
        if self.structure_classifier is not None:
            output = self.structure_classifier(enhanced_batch)
        else:
            output = ModelOutput(
                logits=self.model(images),
                embeddings=(
                    _feature_projection(self.model, images)
                    if callable(getattr(self.model, "forward_features", None))
                    else None
                ),
            )
        if self.mmd is not None:
            if batch.reference_images is None:
                raise ValueError("Font alignment requires reference_images in the batch")
            source = _feature_projection(self.model, images).flatten(1)
            reference = _feature_projection(self.model, batch.reference_images).flatten(1)
            alignment = self.mmd(F.normalize(source, dim=1), F.normalize(reference, dim=1))
            output.auxiliary_losses["font_mmd"] = alignment
            output.diagnostics["font_mmd_raw"] = alignment.detach()
        return output


def build_degradation_pipeline(
    degradation_types: Sequence[str] = ("seal",),
    severity_min: float = 0.2,
    severity_max: float = 0.8,
    probability: float = 0.7,
) -> DegradationPipeline:
    return create_degradation_pipeline(
        degradation_types=list(degradation_types),
        severity_range=(severity_min, severity_max),
        probability=probability,
    )
