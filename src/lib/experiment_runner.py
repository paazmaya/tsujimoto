"""Single training/evaluation path for research ablations."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sized
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader

from .base_trainer import CNNTrainer
from .character_structure import CharacterStructureProvider
from .config import ExperimentConfig
from .experiment_components import (
    CompositeResearchClassifier,
    EnhancedDataset,
    build_degradation_pipeline,
)
from .experiment_runtime import (
    ClassificationMetrics,
    build_run_manifest,
    move_batch_to_device,
    normalize_batch,
    normalize_model_output,
    resolve_device,
    seed_everything,
    write_json,
)
from .font_alignment import FontRenderer
from .hierarchical_retrieval import PrototypeBank
from .models import HierCodeNet, KanjiViT, LightweightKanjiNet
from .trajectory_processing import TrajectoryLRUClassifier


def run_experiment(
    config: ExperimentConfig,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    dataset_name: str,
    device: str = "auto",
) -> dict[str, Any]:
    """Train one comparable run and persist its manifest, history, and summary."""
    seed_everything(config.random_seed)
    resolved_device = resolve_device(device)
    enhancements = set(config.enabled_enhancements)
    if config.font_alignment_weight > 0 and "font_mmd" not in enhancements:
        config.font_alignment_weight = 0

    structure = CharacterStructureProvider(config.structure_path) if config.structure_path else None
    needs_structure = bool(enhancements & {"entropy_structure", "radical_verification"})
    if needs_structure and structure is None:
        raise ValueError("Entropy/radical enhancements require --structure-path")
    renderer = _build_renderer(config, structure) if "font_mmd" in enhancements else None
    enhanced_train, enhanced_validation = _enhance_loaders(
        train_loader,
        validation_loader,
        renderer,
        structure if needs_structure or renderer is not None else None,
    )

    base_model = _build_backbone(config, resolved_device)
    if "lru_trajectory" in enhancements:
        model = TrajectoryLRUClassifier(
            config.num_classes,
            trajectory_embedding_dim=config.trajectory_embedding_dim,
            image_backbone=base_model,
            image_feature_dim=_feature_dim(base_model),
        ).to(resolved_device)
    else:
        degradation = (
            build_degradation_pipeline(
                ("seal",),
                config.seal_severity_min,
                config.seal_severity_max,
                config.seal_probability,
            )
            if "seal_augmentation" in enhancements
            else None
        )
        model = CompositeResearchClassifier(
            base_model,
            config.num_classes,
            degradation=degradation,
            font_alignment_weight=(
                config.font_alignment_weight if "font_mmd" in enhancements else 0.0
            ),
            structure=structure,
            entropy_structure="entropy_structure" in enhancements,
            radical_verification="radical_verification" in enhancements,
            top_k=config.radical_top_k,
            margin_threshold=config.radical_margin_threshold,
        ).to(resolved_device)

    run_name = (
        config.experiment_name
        or f"{config.backbone}-{'-'.join(sorted(enhancements)) or 'baseline'}"
    )
    config.experiment_name = run_name
    run_dir = Path(config.results_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    split_fingerprint = _loader_fingerprint(train_loader, validation_loader)
    write_json(
        run_dir / "manifest.json",
        build_run_manifest(
            config,
            dataset_name=dataset_name,
            split_fingerprint=split_fingerprint,
            device=resolved_device,
        ),
    )
    write_json(run_dir / "config.json", config.model_dump(mode="json"))

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    trainer = CNNTrainer(
        model=model,
        train_loader=enhanced_train,
        val_loader=enhanced_validation,
        optimizer=optimizer,
        device=str(resolved_device),
        checkpoint_dir=str(run_dir / "checkpoints"),
        model_type="experiment",
        num_classes=config.num_classes,
        image_size=config.image_size,
        loss_component_weights={"font_mmd": config.font_alignment_weight},
    )
    history = trainer.train(num_epochs=config.epochs)
    trainer.save_training_history(str(run_dir / "history.json"))
    profiles = tuple(config.evaluation_profiles)
    if "seal_augmentation" in enhancements and "seal" not in profiles:
        profiles = (*profiles, "seal")
    profile_metrics = _evaluate_profiles(
        model,
        enhanced_validation,
        profiles,
        config,
        resolved_device,
    )
    latency_ms = _measure_latency(model, enhanced_validation, resolved_device)

    prototype_metrics = None
    if "multi_prototypes" in enhancements and "lru_trajectory" not in enhancements:
        prototype_metrics = _evaluate_prototypes(
            model,
            enhanced_train,
            enhanced_validation,
            config,
            resolved_device,
        )
    summary = {
        "schema_version": 1,
        "run_name": config.experiment_name,
        "dataset": dataset_name,
        "split_fingerprint": split_fingerprint,
        "device": str(resolved_device),
        "enhancements": sorted(enhancements),
        "best_epoch": trainer.best_epoch + 1,
        "best_validation_accuracy": trainer.best_val_accuracy,
        "final_validation_metrics": {
            "top_1_accuracy": history["val_accuracy"][-1],
            "top_5_accuracy": history.get("val_top_5_accuracy", [0.0])[-1],
            "macro_recall": history.get("val_macro_recall", [0.0])[-1],
            "macro_f1": history.get("val_macro_f1", [0.0])[-1],
        },
        "prototype_validation_metrics": prototype_metrics,
        "evaluation_profiles": profile_metrics,
        "inference_latency_ms": latency_ms,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_bytes": sum(
            parameter.numel() * parameter.element_size() for parameter in model.parameters()
        ),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "checkpoint_bytes": sum(
            path.stat().st_size for path in (run_dir / "checkpoints").glob("*")
        ),
        "config": config.model_dump(mode="json"),
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "per_class_validation.json", trainer.last_per_class_metrics)
    return summary


def _build_backbone(config: ExperimentConfig, device: torch.device) -> nn.Module:
    if config.backbone == "cnn":
        return LightweightKanjiNet(
            config.num_classes, input_channels=1, image_size=config.image_size
        ).to(device)
    if config.backbone == "hiercode":
        return HierCodeNet(config.num_classes, input_channels=1, image_size=config.image_size).to(
            device
        )
    if config.backbone == "vit":
        return KanjiViT(
            config.num_classes,
            image_size=config.image_size,
            input_channels=1,
        ).to(device)
    raise ValueError(f"Unknown backbone: {config.backbone}")


def _feature_dim(model: nn.Module) -> int:
    fc2 = getattr(model, "fc2", None)
    if isinstance(fc2, nn.Linear):
        return fc2.in_features
    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, nn.Linear):
        return classifier.in_features
    raise TypeError(f"Cannot infer features for {type(model).__name__}")


def _load_class_mapping(path: str | Path) -> dict[int, str]:
    with Path(path).open(encoding="utf-8") as stream:
        payload = json.load(stream)
    mapping = payload.get("class_to_character", payload)
    return {int(key): str(value) for key, value in mapping.items()}


def _build_renderer(
    config: ExperimentConfig,
    structure: CharacterStructureProvider | None,
) -> FontRenderer:
    if not config.font_paths:
        raise ValueError("font_mmd requires at least one --font-path")
    mapping = (
        structure.class_to_character
        if structure is not None and structure.class_to_character
        else _load_class_mapping(config.class_mapping_path)
        if config.class_mapping_path
        else {}
    )
    if not mapping:
        raise ValueError("font_mmd requires class mappings via structure or --class-mapping-path")
    return FontRenderer(config.font_paths[0], mapping, config.image_size)


def _enhance_loaders(
    train_loader: DataLoader,
    validation_loader: DataLoader,
    renderer: FontRenderer | None,
    structure: CharacterStructureProvider | None,
) -> tuple[DataLoader, DataLoader]:
    if renderer is None and structure is None:
        return train_loader, validation_loader

    def rebuild(loader: DataLoader, training: bool) -> DataLoader:
        dataset = EnhancedDataset(loader.dataset, renderer, structure)
        generator = torch.Generator().manual_seed(configured_seed(loader))
        return DataLoader(
            dataset,
            batch_size=loader.batch_size,
            shuffle=training,
            num_workers=loader.num_workers,
            generator=generator,
        )

    return rebuild(train_loader, True), rebuild(validation_loader, False)


def configured_seed(loader: DataLoader) -> int:
    generator = getattr(loader, "generator", None)
    if generator is None:
        return 42
    return int(generator.initial_seed() % (2**32))


def _forward_features(model: nn.Module, images: Tensor) -> Tensor:
    method = getattr(model, "forward_features", None)
    if not callable(method):
        raise TypeError(f"{type(model).__name__} does not expose forward_features()")
    features = cast(Callable[[Tensor], Tensor], method)(images)
    return features.flatten(1)


def _extract_feature_embedding(model: nn.Module, batch) -> Tensor:
    wrapped = getattr(model, "model", None)
    if isinstance(wrapped, nn.Module) and callable(getattr(wrapped, "forward_features", None)):
        return _forward_features(wrapped, batch.images)
    structure_classifier = getattr(model, "structure_classifier", None)
    structure_model = getattr(structure_classifier, "model", None)
    if isinstance(structure_model, nn.Module):
        return _forward_features(structure_model, batch.images)
    if callable(getattr(model, "forward_features", None)):
        return _forward_features(model, batch.images)
    raise TypeError("Prototype evaluation requires forward_features()")


@torch.no_grad()
def _evaluate_prototypes(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: ExperimentConfig,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    by_class: list[list[Tensor]] = [[] for _ in range(config.num_classes)]
    for raw_batch in train_loader:
        batch = normalize_batch(raw_batch)
        batch.images = batch.images.to(device)
        embeddings = _extract_feature_embedding(model, batch)
        for label, embedding in zip(batch.labels.tolist(), embeddings, strict=True):
            if len(by_class[label]) < config.prototype_sample_limit:
                by_class[label].append(embedding.detach().cpu())
    available = [torch.stack(items) for items in by_class if items]
    if not available:
        raise RuntimeError("Prototype evaluation did not collect any embeddings")
    embedding_dim = available[0].shape[1]
    bank = PrototypeBank(config.num_classes, embedding_dim, config.prototypes_per_class)
    padded_embeddings = torch.cat(available)
    padded_labels = torch.cat(
        [
            torch.full((len(items),), index, dtype=torch.long)
            for index, items in enumerate(by_class)
            if items
        ]
    )
    bank.fit(padded_embeddings, padded_labels)
    metrics = ClassificationMetrics(config.num_classes)
    for raw_batch in validation_loader:
        batch = normalize_batch(raw_batch)
        batch.images = batch.images.to(device)
        prototype_buffer = bank.prototypes
        embeddings = _extract_feature_embedding(model, batch).to(prototype_buffer.device)
        metrics.update(bank.score(embeddings), batch.labels)
    return {
        "prototypes_per_class": config.prototypes_per_class,
        "metrics": metrics.compute(),
        "per_class": metrics.per_class(),
    }


def _loader_fingerprint(train_loader: DataLoader, validation_loader: DataLoader) -> str:
    digest = hashlib.sha256()
    for loader in (train_loader, validation_loader):
        sized_dataset = cast(Sized, loader.dataset)
        dataset_length = len(sized_dataset)
        digest.update(str(dataset_length).encode())
        for index in sorted(range(0, dataset_length, max(dataset_length // 64, 1))):
            raw = loader.dataset[index]
            label = raw["labels"] if isinstance(raw, dict) else raw[-1]
            digest.update(str(int(label)).encode())
    return digest.hexdigest()


@torch.no_grad()
def _evaluate_profiles(
    model: nn.Module,
    validation_loader: DataLoader,
    profiles: tuple[str, ...],
    config: ExperimentConfig,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    seal_pipeline = build_degradation_pipeline(
        ("seal",),
        config.seal_severity_min,
        config.seal_severity_max,
        1.0,
    ).to(device)
    results = {}
    for profile in profiles:
        if profile not in {"clean", "seal", "seal_overlay"}:
            raise ValueError(f"Unknown evaluation profile: {profile}")
        metrics = ClassificationMetrics(config.num_classes)
        for raw_batch in validation_loader:
            batch = move_batch_to_device(normalize_batch(raw_batch), device)
            if profile in {"seal", "seal_overlay"}:
                batch.images = seal_pipeline(batch.images, severity=config.seal_severity_max)
            output = normalize_model_output(
                model(batch)
                if bool(getattr(model, "expects_evaluation_batch", False))
                else model(batch.images)
            )
            metrics.update(output.logits, batch.labels)
        results[profile] = metrics.compute()
    return results


@torch.no_grad()
def _measure_latency(
    model: nn.Module,
    validation_loader: DataLoader,
    device: torch.device,
    warmup: int = 3,
    runs: int = 10,
) -> float:
    model.eval()
    raw_batch = next(iter(validation_loader))
    batch = move_batch_to_device(normalize_batch(raw_batch), device)

    def callable_model():
        if bool(getattr(model, "expects_evaluation_batch", False)):
            return model(batch)
        return model(batch.images)

    for _ in range(warmup):
        callable_model()
    if device.type == "cuda":  # pragma: no cover - accelerator synchronization
        torch.cuda.synchronize()
    elif device.type == "mps":  # pragma: no cover - accelerator synchronization
        torch.mps.synchronize()
    started = time.perf_counter()
    for _ in range(runs):
        callable_model()
    if device.type == "cuda":  # pragma: no cover - accelerator synchronization
        torch.cuda.synchronize()
    elif device.type == "mps":  # pragma: no cover - accelerator synchronization
        torch.mps.synchronize()
    return (time.perf_counter() - started) * 1000 / runs
