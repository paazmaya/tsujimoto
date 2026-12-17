from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.lib import (
    base_trainer,
    conversion,
    model_export,
    restoration,
    setup_verification,
    trajectory_processing,
)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(4, 3)

    def forward(self, x):
        return self.classifier(x.flatten(1)[:, :4])


def test_conversion_remaining_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    model = Tiny()
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"x")
    monkeypatch.setattr(
        conversion.torch, "load", lambda *_a, **_k: (_ for _ in ()).throw(OSError("bad"))
    )
    with pytest.raises(OSError):
        conversion.load_model_checkpoint(str(path), "cnn", 3)
    monkeypatch.setattr(
        conversion.torch, "load", lambda *_a, **_k: {"classifier.weight": torch.ones(3, 4)}
    )
    for model_type in ("hiercode", "hiercode_higita", "qat", "rnn", "vit"):
        try:
            conversion.load_model_checkpoint(str(path), model_type, 3, image_size=32)
        except (RuntimeError, TypeError):
            pass
    quantized = torch.quantize_per_tensor(torch.ones(1, 2), 1.0, 0, torch.qint8)
    monkeypatch.setattr(conversion.torch, "load", lambda *_a, **_k: {"x": quantized})
    conversion.load_model_checkpoint(str(path), "cnn", 3)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    assert conversion.calculate_model_size(model, True) > conversion.calculate_model_size(model)
    monkeypatch.setattr(
        conversion.torch.quantization, "quantize_dynamic", lambda model, *_a, **_k: model
    )
    conversion.quantize_model_int8(model, "cpu")
    modules = SimpleNamespace(
        nn=SimpleNamespace(Linear4bit=lambda in_f, out_f, **kwargs: nn.Linear(in_f, out_f))
    )
    monkeypatch.setitem(__import__("sys").modules, "bitsandbytes", modules)
    monkeypatch.setitem(__import__("sys").modules, "bitsandbytes.nn", modules.nn)
    sequential = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    conversion.quantize_model_4bit_nf4(sequential, "cpu")
    conversion.quantize_model_4bit_fp4(sequential, "cpu")
    monkeypatch.delitem(__import__("sys").modules, "bitsandbytes", raising=False)
    monkeypatch.delitem(__import__("sys").modules, "bitsandbytes.nn", raising=False)
    monkeypatch.setitem(__import__("builtins").__dict__, "_missing", True)
    real_import = __import__

    def blocked(name, *args, **kwargs):
        if name.startswith("bitsandbytes"):
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked)
    with pytest.raises(ImportError):
        conversion.quantize_model_4bit_nf4(model, "cpu")
    with pytest.raises(ImportError):
        conversion.quantize_model_4bit_fp4(model, "cpu")

    class NoState:
        def state_dict(self):
            return {}

    monkeypatch.setattr(conversion, "quantize_model_int8", lambda *_a, **_k: (NoState(), 1, 0))
    monkeypatch.setattr(conversion.torch, "save", lambda state, buf: buf.write(b"x"))
    metadata = conversion.quantize_model(model, "none")[1]
    assert metadata["compression_ratio"] >= 0


def test_base_trainer_remaining_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    train = [(torch.ones(2, 1, 2, 2), torch.tensor([0, 1]))] * 100
    model = Tiny()
    trainer = base_trainer.CNNTrainer(
        model,
        train,
        train[:1],
        torch.optim.SGD(model.parameters(), lr=0.01),
        checkpoint_dir=str(tmp_path / "train"),
        num_classes=3,
    )
    trainer.train_epoch()
    trainer.patience = 1
    trainer.patience_counter = 1
    trainer.train_epoch = lambda: (1.0, 0.0)
    trainer.validate = lambda: (1.0, 0.0)
    trainer._last_classification_metrics = {"macro_recall": 0.0, "macro_f1": 0.0}
    trainer.train(2, early_stopping=True, save_best_model=False)
    trainer.load_best_model()
    vit = base_trainer.ViTTrainer(
        Tiny(),
        [],
        [],
        torch.optim.SGD(Tiny().parameters(), lr=0.1),
        checkpoint_dir=str(tmp_path / "vit"),
    )
    vit.device = "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.amp, "GradScaler", lambda _device: object())
    vit.enable_mixed_precision()
    vit.device = "cpu"
    vit.train_loader = [(torch.ones(1, 1, 2, 2), torch.tensor([0]))]
    vit.optimizer = torch.optim.SGD(vit.model.parameters(), lr=0.1)
    vit.use_mixed_precision = True
    vit.scaler = None
    monkeypatch.setattr(torch, "autocast", lambda **_k: nullcontext())
    with pytest.raises(RuntimeError):
        vit.train_epoch()

    qat_model = Tiny()
    qat = base_trainer.QATTrainer(
        qat_model,
        train[:1],
        train[:1],
        torch.optim.SGD(qat_model.parameters(), lr=0.1),
        checkpoint_dir=str(tmp_path / "qat"),
    )
    monkeypatch.setattr(torch.ao.quantization, "get_default_qat_qconfig", lambda _backend: object())
    monkeypatch.setattr(torch.quantization, "prepare_qat", lambda *_a, **_k: None)
    monkeypatch.setattr(torch.quantization, "convert", lambda *_a, **_k: None)
    qat._enable_qat()
    qat._convert_to_quantized()

    class BadTuple(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def forward(self, _x):
            return "a", torch.ones(1)

    aux = base_trainer.HierCodeHiGITATrainer(
        BadTuple(),
        train[:1],
        train[:1],
        torch.optim.SGD(BadTuple().parameters(), lr=0.1),
        checkpoint_dir=str(tmp_path / "aux"),
    )
    with pytest.raises(TypeError):
        aux.forward_pass(train[0])
    aux.model = lambda _x: torch.ones(2, 3)
    aux.forward_pass(train[0])
    aux.model = lambda _x: object()
    with pytest.raises(TypeError):
        aux.forward_pass(train[0])


def test_model_export_all_formats(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    model = Tiny()
    exporter = model_export.ModelExporter(model, "cnn", 3, "cpu", 2)
    monkeypatch.setattr(model_export, "quantize_model", lambda value, *_a: (value, {"q": True}))
    pytorch_path, _ = exporter.export_pytorch(str(tmp_path / "model.pt"), "int8")
    assert Path(pytorch_path).exists()
    monkeypatch.setattr(torch.onnx, "export", lambda *_a, **_k: Path(_a[2]).write_bytes(b"x"))
    monkeypatch.setattr(model_export, "validate_onnx_model", lambda _path: False)
    onnx_path, metadata = exporter.export_onnx(str(tmp_path / "model.onnx"))
    assert Path(onnx_path).exists() and metadata["num_classes"] == 3
    monkeypatch.setattr(model_export, "validate_onnx_model", lambda _path: True)
    exporter.export_onnx(str(tmp_path / "model2.onnx"))
    monkeypatch.setattr(
        torch.onnx, "export", lambda *_a, **_k: (_ for _ in ()).throw(OSError("bad"))
    )
    with pytest.raises(OSError):
        exporter.export_onnx(str(tmp_path / "bad.onnx"))

    safetensors = SimpleNamespace(
        torch=SimpleNamespace(save_file=lambda state, path: Path(path).write_bytes(b"x"))
    )
    monkeypatch.setitem(__import__("sys").modules, "safetensors", safetensors)
    monkeypatch.setitem(__import__("sys").modules, "safetensors.torch", safetensors.torch)
    exporter.export_safetensors(str(tmp_path / "model.safetensors"), "int8")
    exporter.export_safetensors(str(tmp_path / "model2.safetensors"), "bfloat16")
    assert exporter.export(str(tmp_path / "generic.pt"), "pytorch")[0].endswith(".pt")
    monkeypatch.setattr(torch.onnx, "export", lambda *_a, **_k: Path(_a[2]).write_bytes(b"x"))
    assert exporter.export(str(tmp_path / "generic.onnx"), "onnx")[0].endswith(".onnx")
    assert exporter.export(str(tmp_path / "generic.safetensors"), "safetensors")[0].endswith(
        ".safetensors"
    )
    monkeypatch.setattr(exporter, "export_gguf", lambda output_path, *_a, **_k: (output_path, {}))
    assert exporter.export(str(tmp_path / "generic.gguf"), "gguf")
    with pytest.raises(ValueError):
        exporter.export(str(tmp_path / "bad"), "bad")


def test_setup_verification_remaining_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    verifier = setup_verification.SetupVerifier(str(tmp_path))
    monkeypatch.setattr(setup_verification.sys, "real_prefix", "venv", raising=False)
    assert verifier.verify_virtual_environment()
    monkeypatch.setattr(setup_verification.importlib.util, "find_spec", lambda _name: object())
    assert verifier.verify_dependencies()
    monkeypatch.setattr(setup_verification.importlib.util, "find_spec", lambda _name: None)
    assert verifier.verify_dependencies()["bitsandbytes"] is False
    monkeypatch.setattr(setup_verification.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(setup_verification.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(setup_verification.torch.cuda, "get_device_name", lambda _i: "gpu")
    monkeypatch.setattr(
        setup_verification.torch.cuda,
        "get_device_properties",
        lambda _i: SimpleNamespace(total_memory=2e10),
    )
    monkeypatch.setattr(setup_verification.torch, "zeros", lambda *_a, **_k: object())
    monkeypatch.setattr(setup_verification.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.delattr(setup_verification.torch.backends.mps, "is_available", raising=False)
    verifier.verify_gpu_setup()
    monkeypatch.setattr(setup_verification.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        setup_verification.torch.backends.mps, "is_available", lambda: False, raising=False
    )
    assert verifier.verify_gpu_setup()["device_type"] == "cpu"
    monkeypatch.setitem(
        __import__("sys").modules,
        "psutil",
        SimpleNamespace(virtual_memory=lambda: (_ for _ in ()).throw(OSError("bad"))),
    )
    verifier.verify_system_resources()
    verifier.verify_dataset_structure(str(tmp_path))
    verifier.verify_dataset_structure()
    verifier.verify_etl9g_datasets(str(tmp_path))
    etl = tmp_path / "etl9g"
    etl.mkdir()
    (tmp_path / "metadata.json").write_text("bad")
    (etl / "chunk_info.json").write_text('{"chunks":["missing"]}')
    (etl / "broken_chunk_0.npz").write_bytes(b"bad")
    verifier.verify_etl9g_datasets(str(tmp_path))
    monkeypatch.setattr(setup_verification.torch.cuda, "is_available", lambda: True)
    assert verifier.estimate_training_time()
    monkeypatch.setattr(
        setup_verification.torch.cuda,
        "get_device_properties",
        lambda _i: SimpleNamespace(total_memory=1e10),
    )
    assert verifier.estimate_training_time()


def test_restoration_and_trajectory_remaining_paths():
    image = torch.rand(1, 1, 16, 16)
    traditional = restoration.TraditionalBinarization()
    for method in ("otsu", "adaptive", "kmeans"):
        traditional.method = method
        assert traditional(image).shape == image.shape
    traditional.method = "bad"
    with pytest.raises(ValueError):
        traditional(image)
    removal = restoration.SealsRemovalModule()
    sealed = torch.cat(
        [torch.ones_like(image) * 0.8, torch.zeros_like(image), torch.zeros_like(image)], 1
    )
    assert removal(sealed)[0].shape == sealed.shape
    removal._inpaint(sealed, torch.zeros(1, 1, 16, 16), "diffusion")
    removal._inpaint(sealed, torch.zeros(1, 1, 16, 16), "mask")
    removal._inpaint(sealed, torch.zeros(1, 1, 16, 16), "bad")
    preprocessor = restoration.RestorationPreprocessor(restoration.RestorationConfig())
    assert preprocessor(sealed)["restored"].shape == (1, 1, 16, 16)
    assert restoration.create_restoration_preprocessor()

    backbone = nn.Sequential(nn.Flatten(), nn.Linear(4, 4))
    classifier = trajectory_processing.TrajectoryLRUClassifier(
        3, 3, image_backbone=backbone, image_feature_dim=4
    )
    batch = SimpleNamespace(
        images=torch.ones(2, 1, 2, 2),
        trajectories=torch.ones(2, 4, 3),
        trajectory_lengths=torch.tensor([4, 2]),
    )
    assert classifier(batch).shape == (2, 3)
    hybrid = trajectory_processing.HybridTrajectoryVisionModel(
        image_feature_dim=4, trajectory_embedding_dim=3, fusion_dim=4, num_classes=3
    )
    with pytest.raises(ValueError):
        hybrid(None, None)
    assert hybrid(torch.ones(2, 4), None)["logits"].shape == (2, 3)
    assert hybrid(None, torch.ones(2, 3))["logits"].shape == (2, 3)
    assert hybrid(torch.ones(2, 4), torch.ones(2, 3))["logits"].shape == (2, 3)
    assert len(trajectory_processing.create_trajectory_encoder(3, 4, 2)) == 3
