import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.lib import (
    character_mapping,
    checkpoint,
    conversion,
    dataset_router,
    documentation,
    experiment_runner,
    granular_encoders,
    lightning_trainer,
    metadata_generator,
    onnx_analysis,
    restoration_pipeline,
    system,
)
from src.lib import (
    config as config_module,
)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(4, 3)

    def forward_features(self, x):
        return x.flatten(1)[:, :4]

    def forward(self, x):
        return self.classifier(self.forward_features(x))


def test_documentation_remaining_paths(tmp_path: Path):
    config = SimpleNamespace(
        num_classes=3,
        image_size=32,
        batch_size=2,
        learning_rate=0.01,
        epochs=2,
        optimizer="adamw",
        scheduler="cosine",
        augment_enabled=False,
        val_split=0.1,
        test_split=0.1,
    )
    generator = documentation.DocumentationGenerator(str(tmp_path))
    generator.generate_api_docs()
    assert (tmp_path / "api" / "config.md").exists()
    card = documentation.ModelCardGenerator("tiny", config)
    assert "3" in card.generate()
    assert "0.5000" in card.generate({"accuracy": 0.5}, limitations=["limit"])
    assert "count" in card.generate({"count": 2})
    assert card._format_config()
    card.save(tmp_path / "MODEL_CARD.md")
    config.model_dump = lambda: {"x": 1}
    assert '"x"' in documentation.ModelCardGenerator("tiny", config)._format_config()
    documentation.create_documentation_generator(str(tmp_path))
    documentation.create_model_card_generator("tiny", config)


def test_character_mapping_edge_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    metadata = tmp_path / "metadata.json"
    metadata.write_text('{"jis_to_class":{"x":1}}')
    generator = character_mapping.CharacterMappingGenerator()
    monkeypatch.setattr(
        generator.converter,
        "jis_to_unicode",
        lambda _value: (_ for _ in ()).throw(ValueError("bad")),
    )
    assert generator.generate_from_metadata(metadata)[0] == {}
    monkeypatch.setattr(
        "src.lib.datasets.load_chunked_dataset", lambda _path: (np.ones((2, 1)), np.array([1, 2]))
    )
    combined = tmp_path / "combined_all_etl"
    combined.mkdir()
    (combined / "metadata.json").write_text('{"jis_to_class":{"x":1}}')
    mapping, _ = generator.generate_complete_mapping(str(tmp_path), tmp_path / "output")
    assert mapping
    assert generator.generate_complete_mapping(str(tmp_path), None)
    (combined / "metadata.json").unlink()
    generator.generate_complete_mapping(str(tmp_path), tmp_path / "missing-meta")


def test_system_archive_and_gpu_edges(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(Path, "resolve", lambda _self: (_ for _ in ()).throw(OSError("bad")))
    assert not system._is_within_directory(tmp_path, tmp_path / "x")
    monkeypatch.undo()
    tar_path = tmp_path / "unsafe.tar"
    with tarfile.open(tar_path, "w") as archive:
        target = tmp_path / "x"
        target.write_text("x")
        archive.add(target, arcname="safe")
    with pytest.raises(ValueError):
        system.safe_extract_tar(tar_path, tmp_path / "out", max_total_bytes=0)
    monkeypatch.setattr(
        tarfile.TarFile,
        "extract",
        lambda *args, **kwargs: (_ for _ in ()).throw(TypeError("filter")),
    )
    with pytest.raises(TypeError):
        system.safe_extract_tar(tar_path, tmp_path / "fallback")
    monkeypatch.undo()
    zip_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("link", "x")
        info = archive.getinfo("link")
        info.external_attr = 0o120777 << 16
    # Re-open and patch the returned info to cover symlink rejection.
    with pytest.raises(ValueError):
        system.safe_extract_zip(zip_path, tmp_path / "zip-out")
    with pytest.raises(ValueError):
        system.safe_extract_zip(zip_path, tmp_path / "zip-size", max_total_bytes=0)
    monkeypatch.setattr(
        system.torch.cuda, "is_available", lambda: (_ for _ in ()).throw(RuntimeError("bad"))
    )
    assert not system.check_gpu_availability()
    monkeypatch.setattr(system.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(system.psutil, "cpu_freq", lambda: SimpleNamespace(current=3000))
    assert not system.get_system_info()["gpu_available"]


def test_granular_encoder_remaining_branches():
    entropy = granular_encoders.EntropyAwareStructuralEncoder(4, 4, torch.ones(4))
    with pytest.raises(ValueError):
        entropy(torch.ones(2, 2, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool))
    stroke = torch.ones(2, 2, 4)
    radical = granular_encoders.RadicalEncoder(input_dim=4, embedding_dim=4, num_classes=3)
    assert radical(torch.ones(2, 4), stroke)["embedding"].shape == (2, 4)
    text = granular_encoders.TextEncoder(vocab_size=10, embedding_dim=8)
    assert text(torch.ones(2, 3, dtype=torch.long)).shape == (2, 8)
    assert text(torch.ones(2, 3, dtype=torch.long), torch.zeros(2, 3, dtype=torch.bool)).shape == (
        2,
        8,
    )
    fusion = granular_encoders.MultiGranularityFusionModule(4, 4, 4)
    with pytest.raises(ValueError):
        fusion(None, None, None)
    loss = granular_encoders.CrossLevelConsistencyLoss(stroke_dim=2, radical_dim=5, character_dim=8)
    assert loss(torch.ones(2, 2), torch.ones(2, 5), torch.ones(2, 3)).ndim == 0
    assert loss(torch.ones(2, 2), torch.ones(2, 5), torch.ones(2, 8)).ndim == 0


def test_metadata_checkpoint_and_runner_edge_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    chunk = metadata_generator.ChunkMetadataGenerator()
    monkeypatch.setattr(
        chunk,
        "generate_for_dataset",
        lambda path, force=False: path.exists() and (path / "chunk_info.json").exists(),
    )
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(chunk, "DEFAULT_DATASETS", ["empty"])
    empty = data / "empty"
    empty.mkdir()
    (empty / "chunk_info.json").write_text("{}")
    chunk.generate_all(str(data))
    monkeypatch.setattr(chunk, "generate_for_dataset", lambda *_a, **_k: False)
    chunk.generate_all(str(data))
    root = metadata_generator.RootMetadataGenerator()
    monkeypatch.setattr(
        Path, "exists", lambda self: self.name == "bad" or str(self).endswith("etl9g")
    )
    assert not root.create_root_metadata(str(data))
    research = metadata_generator.ResearchDatasetMetadataGenerator(tmp_path / "registry")
    monkeypatch.setattr(
        research.registry, "register", lambda _m: (_ for _ in ()).throw(OSError("bad"))
    )
    assert not any(research.register_etl_datasets().values())

    manager = checkpoint.CheckpointManager(str(tmp_path / "gone"), "cnn")
    model = Tiny()
    monkeypatch.setattr(
        checkpoint.torch,
        "load",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("bad")),
    )
    with pytest.raises(OSError):
        manager.load_checkpoint(tmp_path / "x", model, None, None)
    manager.approach_dir.rmdir()
    assert manager.find_latest_checkpoint() is None and manager.list_all_checkpoints() == []
    manager.approach_dir.mkdir()
    assert manager.load_checkpoint_for_training(
        model, None, None, "cpu", str(tmp_path / "missing")
    ) == (0, {})
    checkpoint_file = manager.approach_dir / "checkpoint_epoch_001.pt"
    checkpoint_file.write_bytes(b"bad")
    monkeypatch.setattr(
        checkpoint.torch, "load", lambda *_a, **_k: (_ for _ in ()).throw(OSError("bad"))
    )
    assert manager.load_checkpoint_for_training(model, None, None, "cpu") == (0, {})

    config = SimpleNamespace(
        random_seed=1,
        enabled_enhancements=["entropy_structure"],
        font_alignment_weight=0,
        structure_path="",
    )
    loader = DataLoader(TensorDataset(torch.ones(1, 1, 2, 2), torch.tensor([0])))
    with pytest.raises(ValueError):
        experiment_runner.run_experiment(config, loader, loader, dataset_name="x")
    config.enabled_enhancements = ["font_mmd"]
    config.font_alignment_weight = 1
    config.structure_path = ""
    config.font_paths = []
    config.class_mapping_path = ""
    with pytest.raises(ValueError):
        experiment_runner.run_experiment(config, loader, loader, dataset_name="x")
    model = Tiny()
    model.expects_evaluation_batch = True
    model.forward = lambda value: torch.ones(value.images.shape[0], 3)
    monkeypatch.setattr(experiment_runner.torch.cuda, "synchronize", lambda: None)
    assert experiment_runner._measure_latency(model, loader, torch.device("cpu"), 1, 1) >= 0


def test_lightning_trainer_best_checkpoint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    config = SimpleNamespace(
        epochs=1,
        batch_size=1,
        learning_rate=0.1,
        weight_decay=0.0,
        optimizer="adamw",
        scheduler="cosine",
        scheduler_t_max=1,
    )
    trainer = lightning_trainer.LightningTrainer(Tiny(), config, str(tmp_path / "ckpt"))

    class Callback:
        def __init__(self, **kwargs):
            self.best_model_path = ""
            self.best_model_score = None

    class Fake:
        def __init__(self, **kwargs):
            pass

        def fit(self, *_args, **_kwargs):
            pass

    # Execute best-path extraction directly by simulating the callback state.
    monkeypatch.setattr(lightning_trainer, "ModelCheckpoint", Callback)
    monkeypatch.setattr(lightning_trainer, "EarlyStopping", Callback)
    monkeypatch.setattr(lightning_trainer, "TensorBoardLogger", lambda **kwargs: kwargs)

    class RunningTrainer(Fake):
        def __init__(self, **kwargs):
            self.callbacks = kwargs["callbacks"]
            self.fit_calls = 0

        def fit(self, *_args, **_kwargs):
            self.callbacks[0].best_model_path = "epoch_007-val.ckpt"
            self.callbacks[0].best_model_score = torch.tensor(0.9)

    monkeypatch.setattr(lightning_trainer.pl, "Trainer", RunningTrainer)
    trainer.train([], [])
    assert trainer.best_epoch == 7 and trainer.best_val_accuracy == pytest.approx(0.9)


def test_router_config_onnx_restoration_and_remaining_orchestration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    router = dataset_router.DatasetRouter()
    assert router.list_datasets()["etl"]
    assert router.is_etl("etl9g")
    assert router.create_loader("etl9g", str(tmp_path)).dataset_name == "etl9g"
    assert router.create_loader("dkds", str(tmp_path)).dataset_name == "dkds"
    with pytest.raises(ValueError):
        router.create_loader("bad", str(tmp_path))
    assert dataset_router.create_dataset_loaders("etl9g", str(tmp_path)).dataset_name == "etl9g"

    config = config_module.OptimizationConfig()
    saved = tmp_path / "config.json"
    config.save(str(saved))
    assert config_module.OptimizationConfig.load(str(saved)).epochs == config.epochs
    assert config_module.RNNConfig().to_dict()["model_variant"]

    def dim(value):
        return SimpleNamespace(dim_value=value)

    tensor_type = SimpleNamespace(shape=SimpleNamespace(dim=[dim(1)]), elem_type=1)

    def value(name):
        return SimpleNamespace(name=name, type=SimpleNamespace(tensor_type=tensor_type))

    model = SimpleNamespace(
        graph=SimpleNamespace(input=[value("x")], output=[value("y")], node=[], initializer=[]),
        ir_version=1,
        producer_name="p",
        opset_import=[SimpleNamespace(domain="", version=1)],
    )
    path = tmp_path / "model.onnx"
    path.write_bytes(b"x")
    monkeypatch.setattr(onnx_analysis, "ONNX_AVAILABLE", True)
    monkeypatch.setattr(onnx_analysis.onnx, "load", lambda _path: model)
    analyzer = onnx_analysis.ONNXModelAnalyzer(str(path))
    analyzer.info = {}
    analyzer.print_summary()
    analyzer.info = {}
    analyzer.save_analysis(str(tmp_path / "analysis.json"))

    pipeline_config = restoration_pipeline.PipelineConfig(
        freeze_detector=True,
        freeze_restorer=True,
        freeze_classifier=True,
    )
    backbone = nn.Sequential(nn.Conv2d(1, 2, 1))

    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, _image):
            return self.weight.reshape(1, 1)

    detector = Detector()
    restorer = nn.Identity()
    classifier = nn.Linear(2, 3)
    pipeline = restoration_pipeline.DetectionRestorationClassificationPipeline(
        backbone, detector, restorer, classifier, pipeline_config
    )
    result = pipeline(torch.ones(1, 1, 2, 2), return_intermediate=True)
    assert result["classification_features"].shape == (1, 2)
    assert all(not parameter.requires_grad for parameter in detector.parameters())

    # Exercise successful and failed checkpoint resume adapters.
    manager = checkpoint.CheckpointManager(str(tmp_path / "checkpoints"), "cnn")
    model_to_load = Tiny()
    saved = manager.approach_dir / "checkpoint_epoch_001.pt"
    torch.save(
        {"epoch": 1, "model_state_dict": model_to_load.state_dict(), "metrics": {"x": 1}},
        saved,
    )
    assert (
        manager.load_checkpoint_for_training(model_to_load, None, None, "cpu", str(saved))[0] == 2
    )
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"bad")
    assert manager.load_checkpoint_for_training(model_to_load, None, None, "cpu", str(bad)) == (
        0,
        {},
    )

    # Cover fallback metadata existence and root JSON error branches.
    chunk = metadata_generator.ChunkMetadataGenerator()
    monkeypatch.setattr(chunk, "DEFAULT_DATASETS", ["present", "missing"])
    present = tmp_path / "present"
    present.mkdir()
    monkeypatch.setattr(
        chunk,
        "generate_for_dataset",
        lambda path, force=False: path == present,
    )
    chunk.generate_all(str(tmp_path))
    root = metadata_generator.RootMetadataGenerator()
    etl = tmp_path / "etl9g"
    etl.mkdir()
    (etl / "metadata.json").write_text("bad")
    assert not root.create_root_metadata(str(tmp_path), force=True)

    # Run the LRU experiment assembly through its model-specific branch without training.
    monkeypatch.setattr(experiment_runner, "CharacterStructureProvider", lambda _path: object())
    monkeypatch.setattr(experiment_runner, "_enhance_loaders", lambda train, val, *_a: (train, val))
    monkeypatch.setattr(experiment_runner, "_build_backbone", lambda *_a: Tiny())
    monkeypatch.setattr(experiment_runner, "_feature_dim", lambda _model: 4)
    monkeypatch.setattr(experiment_runner, "TrajectoryLRUClassifier", lambda *a, **k: Tiny())
    monkeypatch.setattr(experiment_runner, "CompositeResearchClassifier", lambda *a, **k: a[0])
    monkeypatch.setattr(
        experiment_runner.CNNTrainer,
        "train",
        lambda self, **_k: {
            "val_accuracy": [1],
            "val_top_5_accuracy": [1],
            "val_macro_recall": [1],
            "val_macro_f1": [1],
        },
    )
    monkeypatch.setattr(experiment_runner.CNNTrainer, "save_training_history", lambda *_a: None)
    monkeypatch.setattr(experiment_runner, "_evaluate_profiles", lambda *_a: {})
    monkeypatch.setattr(experiment_runner, "_measure_latency", lambda *_a: 1.0)
    run_loader = DataLoader(TensorDataset(torch.ones(1, 1, 2, 2), torch.tensor([0])))
    structure_path = tmp_path / "structure.json"
    structure_path.write_text("{}")
    run_config = config_module.ExperimentConfig(
        num_classes=3,
        image_size=32,
        results_dir=str(tmp_path / "runs"),
        structure_path=str(structure_path),
        enabled_enhancements=["lru_trajectory"],
    )
    summary = experiment_runner.run_experiment(
        run_config, run_loader, run_loader, dataset_name="synthetic", device="cpu"
    )
    assert summary["enhancements"] == ["lru_trajectory"]

    # Remaining conversion fallback branches use a config with an inferred class count.
    checkpoint_path = tmp_path / "model.pt"
    checkpoint_path.write_bytes(b"x")
    monkeypatch.setattr(
        conversion.torch, "load", lambda *_a, **_k: {"classifier.weight": torch.ones(2, 1)}
    )
    monkeypatch.setattr(conversion, "infer_num_classes_from_state_dict", lambda *_a, **_k: -1)
    (tmp_path / "cnn_config.json").write_text('{"num_classes":3}')
    conversion.load_model_checkpoint(str(checkpoint_path), "cnn", 0, image_size=32)


def test_small_remaining_library_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from src.lib import (
        datasets,
        experiment_components,
        experiment_runtime,
        restoration,
    )

    structure = SimpleNamespace(
        characters={"A": ["x", "y"]},
        encode_classes=lambda *_a, **_k: (
            torch.tensor([[1, 2]]),
            torch.tensor([[1, 1]], dtype=torch.bool),
        ),
    )
    enhanced = experiment_components.EnhancedDataset(
        [{"images": torch.ones(1), "labels": 1}],
        structure=structure,
    )
    assert enhanced.max_structure_length == 2 and enhanced[0]["structure_mask"].all()
    mapped = experiment_components.EnhancedDataset([{"image": torch.ones(1), "label": 1}])
    assert "images" in mapped[0]
    with pytest.raises(TypeError):
        experiment_components.StructureEnhancedClassifier._infer_feature_dim(nn.Identity())

    monkeypatch.setattr(experiment_runtime.torch.cuda, "is_available", lambda: True)
    assert experiment_runtime.resolve_device("auto").type == "cuda"
    monkeypatch.setattr(experiment_runtime.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(experiment_runtime.torch.backends.mps, "is_available", lambda: False)
    assert experiment_runtime.resolve_device("auto").type == "cpu"
    tensor = torch.tensor([[1.0, 2.0]])
    assert experiment_runtime.normalize_model_output((tensor, tensor))
    assert experiment_runtime.normalize_model_output(tensor)
    with pytest.raises(ValueError):
        experiment_runtime.normalize_batch({"images": tensor})

    binary = restoration.TraditionalBinarization()
    assert binary(torch.rand(3, 4, 4)).shape == (1, 4, 4)
    assert binary(torch.rand(1, 3, 4, 4)).shape == (1, 1, 4, 4)
    with pytest.raises(ValueError):
        binary(torch.rand(1, 2, 4, 4))
    assert restoration.TraditionalBinarization._adaptive_binarization(
        torch.rand(1, 5, 5), window_size=4
    ).shape == (1, 5, 5)

    sample = datasets.KanjiDataset([{"image": torch.ones(2, 2), "label": 1}])
    assert len(sample) == 1
    with pytest.raises(FileNotFoundError):
        datasets.KanjiDatasetLoader("absent", tmp_path / "absent").load_dataset()
    with pytest.raises(ValueError):
        datasets._array_to_tensor(np.ones((2, 2, 2, 2)), None)

    loss = granular_encoders.CrossLevelConsistencyLoss(stroke_dim=2, radical_dim=5, character_dim=8)
    assert loss(torch.ones(2, 3), torch.ones(2, 5), torch.ones(2, 8)).ndim == 0
    assert loss(torch.ones(2, 2), torch.ones(2, 3), torch.ones(2, 8)).ndim == 0
    assert loss(torch.ones(2, 2), torch.ones(2, 5), torch.ones(2, 3)).ndim == 0
