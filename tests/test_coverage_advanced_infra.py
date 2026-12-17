import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.lib import (
    experiment_runner,
    lightning_trainer,
    metadata_generator,
    optimization_advanced,
    training_advanced,
)
from src.lib.config import ExperimentConfig
from src.lib.experiment_runtime import EvaluationBatch


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(4, 3)

    def forward_features(self, images):
        return images.flatten(1)[:, :4]

    def forward(self, images):
        return self.classifier(self.forward_features(images))


def _config():
    return SimpleNamespace(
        epochs=2,
        batch_size=2,
        learning_rate=0.01,
        weight_decay=0.001,
        optimizer="adamw",
        scheduler="cosine",
        scheduler_t_max=2,
    )


def test_lightning_trainer_wrappers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    model = Model()
    wrapper = lightning_trainer.LightningTrainer(model, _config(), str(tmp_path / "ckpt"), "cnn")
    loader = [object()]

    class FakeCallback:
        def __init__(self, **kwargs):
            self.best_model_path = ""
            self.best_model_score = None

    class FakeTrainer:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        def fit(self, *_args, **_kwargs):
            return None

        def validate(self, *_args, **_kwargs):
            return [{"val_loss": 0.2, "val_accuracy": 0.8}]

    monkeypatch.setattr(lightning_trainer, "ModelCheckpoint", FakeCallback)
    monkeypatch.setattr(lightning_trainer, "EarlyStopping", FakeCallback)
    monkeypatch.setattr(lightning_trainer, "TensorBoardLogger", lambda **kwargs: kwargs)
    monkeypatch.setattr(lightning_trainer.pl, "Trainer", FakeTrainer)
    assert wrapper.train(loader, loader) == wrapper.history
    assert wrapper.validate(loader) == (0.2, 0.8)
    monkeypatch.setattr(FakeTrainer, "validate", lambda *_a, **_k: [])
    assert wrapper.validate(loader) == (0.0, 0.0)
    assert wrapper.load_best_model() is model
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {"state_dict": {"model.classifier.weight": model.classifier.weight.detach()}}, checkpoint
    )
    wrapper.best_model_path = str(checkpoint)
    monkeypatch.setattr(
        model,
        "load_state_dict",
        lambda state: (_ for _ in ()).throw(RuntimeError("shape")) if state else None,
    )
    with pytest.raises(RuntimeError):
        wrapper.load_best_model()
    monkeypatch.setattr(model, "load_state_dict", lambda state: None)
    wrapper.load_best_model()
    torch.save(model.state_dict(), checkpoint)
    wrapper.load_best_model()
    assert lightning_trainer.create_trainer(model, _config()).model is model


def test_model_optimizer_all_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    optimizer = optimization_advanced.ModelOptimizer(Model())
    monkeypatch.setattr(torch, "randn", lambda *shape, **_kwargs: torch.ones(shape))
    monkeypatch.setattr(torch.onnx, "export", lambda *_a, **_k: None)
    output = tmp_path / "model.onnx"
    assert optimizer.export_onnx(output, (1, 4), optimize=False) == output
    simplify = SimpleNamespace(simplify=lambda _path: (object(), True))
    monkeypatch.setitem(__import__("sys").modules, "onnxsim", simplify)
    monkeypatch.setitem(__import__("sys").modules, "onnx", SimpleNamespace(save=lambda *_a: None))
    optimizer.export_onnx(output, (1, 4), simplify=True)
    monkeypatch.setitem(__import__("sys").modules, "onnxsim", None)
    optimizer.export_onnx(output, (1, 4), simplify=True)
    monkeypatch.setattr(
        torch.onnx, "export", lambda *_a, **_k: (_ for _ in ()).throw(OSError("export"))
    )
    with pytest.raises(OSError):
        optimizer.export_onnx(output)

    original_static = optimizer._quantize_static
    monkeypatch.setattr(optimizer, "_quantize_dynamic", lambda backend: optimizer.model)
    monkeypatch.setattr(optimizer, "_quantize_static", lambda backend, loader: optimizer.model)
    assert optimizer.quantize("dynamic") is optimizer.model
    assert optimizer.quantize("static", calibration_loader=[(torch.ones(1, 4), torch.ones(1))])
    with pytest.raises(ValueError):
        optimizer.quantize("bad")
    with pytest.raises(ValueError):
        original_static("qnnpack", None)
    monkeypatch.setattr(torch.quantization, "prepare", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.quantization, "convert", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.ao.quantization, "get_default_qconfig", lambda _backend: object())
    assert original_static("qnnpack", [(torch.ones(1, 4), torch.ones(1))])
    monkeypatch.setattr(torch.quantization, "quantize_dynamic", lambda model, *_a, **_k: model)
    assert optimizer._quantize_dynamic("qnnpack")

    monkeypatch.setattr(
        "torch.nn.utils.prune.ln_structured",
        lambda layer, name, amount, n, dim: None,
    )
    monkeypatch.setattr(
        "torch.nn.utils.prune.l1_unstructured",
        lambda layer, name, amount: None,
    )
    monkeypatch.setattr("torch.nn.utils.prune.remove", lambda layer, name: None)
    assert optimizer.prune(0.2, "structured") is optimizer.model
    assert optimizer.prune(0.2, "unstructured") is optimizer.model
    assert optimizer.prune(0.2, "structured", ["classifier"]) is optimizer.model
    with pytest.raises(ValueError):
        optimizer.prune(method="bad")
    stats = optimizer.get_compression_stats()
    assert stats["total_parameters"] > 0
    benchmark = optimizer.benchmark_inference((1, 4), 2)
    assert benchmark["num_runs"] == 2
    assert optimization_advanced.create_optimizer(Model())


def test_training_advanced_tracking_and_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = _config()
    model = Model()
    monkeypatch.setattr(
        training_advanced.pl,
        "Trainer",
        lambda **kwargs: SimpleNamespace(fit=lambda *_a, **_k: None),
    )
    monkeypatch.setattr(training_advanced, "ModelCheckpoint", lambda **kwargs: kwargs)
    monkeypatch.setattr(training_advanced, "EarlyStopping", lambda **kwargs: kwargs)
    monkeypatch.setattr(training_advanced, "TensorBoardLogger", lambda **kwargs: kwargs)
    monkeypatch.setattr(training_advanced, "DDPStrategy", lambda **kwargs: kwargs)
    for gpu_count, nodes in ((1, 1), (2, 2)):
        distributed = training_advanced.DistributedTrainer(
            model, config, gpu_count, nodes, str(tmp_path / f"dist-{gpu_count}")
        )
        assert distributed.train([object()], [object()]) == distributed.history
    assert training_advanced.create_distributed_trainer(model, config, 1)

    tracker = training_advanced.ExperimentTracker("run", tmp_path / "tracking")
    tracker.log_params({"epochs": 2})
    tracker.log_metrics({"loss": 1}, step=1)
    tracker.log_metrics({"loss": 0.5})
    artifact = tmp_path / "artifact.txt"
    artifact.write_text("x")
    tracker.log_artifact(artifact)
    tracker.log_artifact(tmp_path / "missing")
    saved = tracker.save_model(model, "model.pt", {"accuracy": 0.8})
    assert tracker.load_model(Model(), "model.pt")
    with pytest.raises(FileNotFoundError):
        tracker.load_model(Model(), "missing.pt")
    assert tracker.save_metadata().exists()
    assert tracker.get_summary()["models"] == [saved]
    assert training_advanced.create_experiment_tracker("factory", tmp_path / "tracking")

    registry = training_advanced.ModelRegistry(tmp_path / "registry")
    entry = registry.register_model("model", saved, "1.0", {"accuracy": 0.8})
    assert entry["version"] == "1.0"
    assert registry.get_model_path("model") == saved
    assert registry.get_model_path("model", "latest") == saved
    assert registry.list_models()["model"] == ["1.0"]
    with pytest.raises(ValueError):
        registry.get_model_path("missing")
    with pytest.raises(ValueError):
        registry.get_model_path("model", "bad")
    loaded = training_advanced.ModelRegistry(tmp_path / "registry")
    assert loaded.list_models()


def test_metadata_generators_all_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    chunk_gen = metadata_generator.ChunkMetadataGenerator()
    assert not chunk_gen.generate_for_dataset(tmp_path / "missing")
    dataset = tmp_path / "etl9g"
    dataset.mkdir()
    assert not chunk_gen.generate_for_dataset(dataset)
    (dataset / "etl9g_chunk_00.npz").write_bytes(b"x")
    assert chunk_gen.generate_for_dataset(dataset)
    assert chunk_gen.generate_for_dataset(dataset)
    assert chunk_gen.generate_for_dataset(dataset, force=True)
    assert chunk_gen.validate_chunks(dataset)
    (dataset / "chunk_info.json").write_text("bad")
    assert not chunk_gen.validate_chunks(dataset)
    (dataset / "chunk_info.json").write_text('{"chunk_files":["missing"]}')
    assert not chunk_gen.validate_chunks(dataset)
    assert not chunk_gen.validate_chunks(tmp_path / "missing")
    assert chunk_gen.generate_all(tmp_path) and chunk_gen.generate_all(tmp_path / "missing") == {}

    root_gen = metadata_generator.RootMetadataGenerator()
    assert not root_gen.create_root_metadata(tmp_path / "missing")
    (dataset / "metadata.json").write_text(
        json.dumps({"num_classes": 2, "total_samples": 3, "target_size": 8})
    )
    assert root_gen.create_root_metadata(str(tmp_path), force=True)
    assert root_gen.create_root_metadata(str(tmp_path))
    assert root_gen.get_metadata_info(tmp_path / "metadata.json")
    assert root_gen.get_metadata_info(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("bad")
    assert root_gen.get_metadata_info(tmp_path / "bad.json") is None
    assert root_gen.verify_metadata(str(tmp_path))
    (tmp_path / "metadata.json").write_text("{}")
    assert not root_gen.verify_metadata(str(tmp_path))
    (tmp_path / "metadata.json").write_text("bad")
    assert not root_gen.verify_metadata(str(tmp_path))

    manager = metadata_generator.DatasetMetadataManager(str(tmp_path))
    monkeypatch.setattr(manager.chunk_gen, "generate_all", lambda *_a, **_k: {"etl9g": True})
    monkeypatch.setattr(manager.root_gen, "create_root_metadata", lambda *_a, **_k: True)
    monkeypatch.setattr(manager.root_gen, "verify_metadata", lambda *_a, **_k: True)
    assert manager.initialize_all_metadata()
    monkeypatch.setattr(manager.root_gen, "verify_metadata", lambda *_a, **_k: False)
    assert not manager.initialize_all_metadata()

    research = metadata_generator.ResearchDatasetMetadataGenerator(tmp_path / "registry")
    assert all(research.register_etl_datasets().values())
    assert research.list_registered_datasets()
    assert research.get_registry() is research.registry
    assert research.get_dataset_info("etl9g")
    assert research.get_dataset_info("missing") is None
    assert research.find_datasets_by_tag("etl")
    assert research.find_datasets_by_language("japanese") == []


def test_experiment_runner_helpers_and_orchestration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    assert experiment_runner._feature_dim(Model()) == 4
    fc2 = nn.Module()
    fc2.fc2 = nn.Linear(5, 3)
    assert experiment_runner._feature_dim(fc2) == 5
    with pytest.raises(TypeError):
        experiment_runner._feature_dim(nn.Identity())
    assert experiment_runner._forward_features(Model(), torch.ones(2, 4)).shape == (2, 4)
    with pytest.raises(TypeError):
        experiment_runner._forward_features(nn.Identity(), torch.ones(2, 4))

    mapping = tmp_path / "mapping.json"
    mapping.write_text('{"class_to_character":{"1":"A"}}')
    assert experiment_runner._load_class_mapping(mapping) == {1: "A"}
    config = ExperimentConfig(
        num_classes=3,
        image_size=32,
        results_dir=str(tmp_path),
        epochs=1,
    )
    config.font_paths = [str(tmp_path / "font.ttf")]
    config.class_mapping_path = str(mapping)
    (tmp_path / "font.ttf").write_bytes(b"x")
    monkeypatch.setattr(experiment_runner, "FontRenderer", lambda *a, **k: object())
    assert experiment_runner._build_renderer(config, None)
    config.font_paths = []
    with pytest.raises(ValueError):
        experiment_runner._build_renderer(config, None)

    dataset = TensorDataset(torch.ones(4, 1, 4, 4), torch.tensor([0, 1, 2, 0]))
    loader = DataLoader(dataset, batch_size=2)
    assert experiment_runner.configured_seed(loader) == 42
    generated = torch.Generator().manual_seed(4)
    seeded = DataLoader(dataset, batch_size=2, generator=generated)
    assert experiment_runner.configured_seed(seeded) == 4
    assert experiment_runner._enhance_loaders(loader, loader, None, None) == (loader, loader)
    monkeypatch.setattr(experiment_runner, "EnhancedDataset", lambda dataset, *_a, **_k: dataset)
    assert experiment_runner._enhance_loaders(loader, loader, object(), object())
    assert experiment_runner._loader_fingerprint(loader, loader)

    wrapped = SimpleNamespace(model=Model())
    batch = EvaluationBatch(torch.ones(2, 1, 4, 4), torch.tensor([0, 1]))
    assert experiment_runner._extract_feature_embedding(wrapped, batch).shape == (2, 4)
    structured = SimpleNamespace(structure_classifier=SimpleNamespace(model=Model()))
    assert experiment_runner._extract_feature_embedding(structured, batch).shape == (2, 4)
    assert experiment_runner._extract_feature_embedding(Model(), batch).shape == (2, 4)
    with pytest.raises(TypeError):
        experiment_runner._extract_feature_embedding(nn.Identity(), batch)
    config.num_classes = 3
    config.prototype_sample_limit = 10
    config.prototypes_per_class = 1
    metrics = experiment_runner._evaluate_prototypes(
        Model(), loader, loader, config, torch.device("cpu")
    )
    assert metrics["metrics"]["samples"] == 4
    monkeypatch.setattr(
        experiment_runner,
        "_extract_feature_embedding",
        lambda *_a: torch.empty(0, 4),
    )
    empty_loader = DataLoader(
        TensorDataset(torch.empty(0, 1, 4, 4), torch.empty(0, dtype=torch.long))
    )
    with pytest.raises(RuntimeError):
        experiment_runner._evaluate_prototypes(
            Model(), empty_loader, empty_loader, config, torch.device("cpu")
        )

    monkeypatch.undo()
    config.evaluation_profiles = ("clean", "seal")
    profiles = experiment_runner._evaluate_profiles(
        Model(), loader, config.evaluation_profiles, config, torch.device("cpu")
    )
    assert set(profiles) == {"clean", "seal"}
    with pytest.raises(ValueError):
        experiment_runner._evaluate_profiles(Model(), loader, ("bad",), config, torch.device("cpu"))
    assert experiment_runner._measure_latency(Model(), loader, torch.device("cpu"), 1, 1) >= 0

    config.enabled_enhancements = []
    config.results_dir = str(tmp_path / "runs")
    monkeypatch.setattr(experiment_runner, "_build_backbone", lambda *_a: Model())
    monkeypatch.setattr(experiment_runner, "CompositeResearchClassifier", lambda *a, **k: a[0])
    monkeypatch.setattr(
        experiment_runner.CNNTrainer,
        "train",
        lambda self, **_k: {
            "train_loss": [1],
            "train_accuracy": [1],
            "val_loss": [1],
            "val_accuracy": [1],
            "val_top_5_accuracy": [1],
            "val_macro_recall": [1],
            "val_macro_f1": [1],
        },
    )
    monkeypatch.setattr(experiment_runner.CNNTrainer, "save_training_history", lambda *_a: None)
    monkeypatch.setattr(experiment_runner, "_evaluate_profiles", lambda *_a: {"clean": {}})
    monkeypatch.setattr(experiment_runner, "_measure_latency", lambda *_a: 1.0)
    summary = experiment_runner.run_experiment(
        config, loader, loader, dataset_name="synthetic", device="cpu"
    )
    assert summary["dataset"] == "synthetic"
    assert experiment_runner._build_backbone(
        ExperimentConfig(backbone="cnn", num_classes=3, image_size=32), torch.device("cpu")
    )
    for name in ("hiercode", "vit"):
        assert experiment_runner._build_backbone(
            ExperimentConfig(backbone=name, num_classes=3, image_size=32),
            torch.device("cpu"),
        )
    with pytest.raises(ValueError):
        experiment_runner._build_backbone(
            ExperimentConfig(backbone="bad", num_classes=3, image_size=32), torch.device("cpu")
        )
