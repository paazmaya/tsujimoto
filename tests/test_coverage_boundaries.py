import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.lib import dataset_handlers, hub, onnx, system, training


class Handler(dataset_handlers.DatasetFormatHandler):
    def get_dataset_manifest(self):
        return dataset_handlers.DatasetManifest(dataset_id="sample", name="Sample")


def test_dataset_handler_preprocessing_and_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    handler = Handler(dataset_handlers.PreprocessingConfig(target_size=4))
    rgb = np.full((6, 8, 3), 100, dtype=np.uint8)
    assert handler.preprocess_image(rgb).shape == (4, 4)
    assert handler.preprocess_image(rgb.astype(np.float32).sum(axis=2)).max() <= 1
    handler.config.normalization = "unit"
    handler.config.gaussian_blur = True
    assert handler.preprocess_image(np.ones((2, 2), dtype=np.uint8)).max() <= 1
    handler.config.normalization = "bad"
    with pytest.raises(ValueError, match="normalization"):
        handler.preprocess_image(np.ones((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="Expected"):
        handler.preprocess_image(np.ones((2,), dtype=np.uint8))
    manifest = handler.get_dataset_manifest()
    assert manifest and manifest.to_dict()["dataset_id"] == "sample"

    registry = dataset_handlers.DatasetRegistry(tmp_path / "registry")
    registry.register(manifest)
    assert registry.list_datasets() == ["sample"]
    assert registry.get_info("sample")["name"] == "Sample"
    assert registry.search("tag") == []
    assert registry.search_by_language("ja") == []
    registry.registry_file.write_text("[]")
    with pytest.raises(ValueError, match="object"):
        dataset_handlers.DatasetRegistry(tmp_path / "registry")


def test_dataset_download_retries_checksum_and_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manager = dataset_handlers.DownloadManager(tmp_path)
    destination = tmp_path / "file.bin"
    destination.write_bytes(b"data")
    digest = hashlib.sha256(b"data").hexdigest()
    assert manager.download_file("file:///bad", destination, checksum=digest)
    assert not manager.download_file("file:///bad", destination, checksum="wrong")
    with pytest.raises(ValueError, match="scheme"):
        manager.download_file("file:///bad", destination, force=True)

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(dataset_handlers, "urlopen", lambda *_a, **_k: Response(b"hello"))
    assert manager.download_file("https://example.test/model", destination, force=True)
    monkeypatch.setattr(
        dataset_handlers, "urlopen", lambda *_a, **_k: (_ for _ in ()).throw(OSError("network"))
    )
    monkeypatch.setattr(dataset_handlers.time, "sleep", lambda _seconds: None)
    assert not manager.download_file(
        "https://example.test/model", destination, force=True, max_retries=2
    )
    monkeypatch.setattr(dataset_handlers, "urlopen", lambda *_a, **_k: Response(b"wrong"))
    assert not manager.download_file(
        "https://example.test/model",
        destination,
        force=True,
        checksum=hashlib.sha256(b"right").hexdigest(),
    )


def test_onnx_boundary_success_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    original = onnx.ONNX_AVAILABLE
    onnx.ONNX_AVAILABLE = False
    assert not onnx.export_to_onnx(object(), (1,), "x")
    assert not onnx.validate_onnx_model("x")
    assert onnx.get_onnx_model_info("x") is None
    assert onnx.test_onnx_inference("x", object()) is None
    onnx.ONNX_AVAILABLE = True
    monkeypatch.setattr(onnx.torch, "randn", lambda *_a: "input")
    monkeypatch.setattr(onnx.torch.onnx, "export", lambda *_a, **_k: None)
    assert onnx.export_to_onnx(object(), (1,), str(tmp_path / "nested" / "model.onnx"))
    monkeypatch.setattr(
        onnx.torch.onnx, "export", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk"))
    )
    assert not onnx.export_to_onnx(object(), (1,), str(tmp_path / "bad.onnx"))

    dim = SimpleNamespace(dim_value=2)
    tensor = SimpleNamespace(shape=SimpleNamespace(dim=[dim]), elem_type=1)
    value = SimpleNamespace(
        name="input",
        type=SimpleNamespace(tensor_type=tensor),
    )
    graph = SimpleNamespace(input=[value], output=[value], initializer=[object()])
    monkeypatch.setattr(onnx.onnx, "load", lambda _path: SimpleNamespace(graph=graph))
    monkeypatch.setattr(onnx.onnx.checker, "check_model", lambda _model: None)
    assert onnx.validate_onnx_model("model.onnx")
    assert onnx.get_onnx_model_info("model.onnx")["num_parameters"] == 1
    monkeypatch.setattr(onnx.onnx, "load", lambda _path: (_ for _ in ()).throw(OSError("bad")))
    assert not onnx.validate_onnx_model("model.onnx")
    assert onnx.get_onnx_model_info("model.onnx") is None

    tensor_input = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.array([1])))
    session = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input")],
        run=lambda *_a, **_k: [np.array([1])],
    )
    monkeypatch.setattr(onnx.onnxruntime, "InferenceSession", lambda _path: session)
    monkeypatch.setattr(onnx.torch, "from_numpy", lambda value: value)
    assert np.asarray(onnx.test_onnx_inference("model.onnx", tensor_input)).shape == (1,)
    monkeypatch.setattr(
        onnx.onnxruntime,
        "InferenceSession",
        lambda _path: (_ for _ in ()).throw(OSError("bad")),
    )
    assert onnx.test_onnx_inference("model.onnx", tensor_input) is None
    onnx.ONNX_AVAILABLE = original


def test_hub_manager_adapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manager = hub.HubModelManager("owner/model", token=None, private=True)
    monkeypatch.setattr(hub, "create_repo", lambda **_kwargs: "url")
    assert manager.create_repo() == "url"
    monkeypatch.setattr(hub, "create_repo", lambda **_kwargs: (_ for _ in ()).throw(OSError("bad")))
    with pytest.raises(OSError):
        manager.create_repo()

    model = tmp_path / "model.pt"
    model.write_bytes(b"model")
    monkeypatch.setattr(hub, "upload_file", lambda **_kwargs: "file-url")
    assert manager.upload_model(model, metadata={"accuracy": 0.9}) == "file-url"
    with pytest.raises(FileNotFoundError):
        manager.upload_model(tmp_path / "missing.pt")
    monkeypatch.setattr(hub, "upload_file", lambda **_kwargs: (_ for _ in ()).throw(OSError("bad")))
    with pytest.raises(OSError):
        manager.upload_model(model)
    with pytest.raises(OSError):
        manager.push_model_card("card")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **_kwargs: str(model))
    assert manager.download_model(cache_dir=tmp_path) == model
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **_kwargs: (_ for _ in ()).throw(OSError("bad")),
    )
    with pytest.raises(OSError):
        manager.download_model()
    info = SimpleNamespace(private=True, downloads=2, last_modified="today", siblings=[])
    monkeypatch.setattr(hub, "model_info", lambda *_a, **_k: info)
    assert manager.get_model_info()["siblings"] == 0
    monkeypatch.setattr(hub, "model_info", lambda *_a, **_k: (_ for _ in ()).throw(OSError("bad")))
    with pytest.raises(OSError):
        manager.get_model_info()
    monkeypatch.setattr(hub, "delete_repo", lambda **_kwargs: None)
    assert manager.delete_repo()
    monkeypatch.setattr(hub, "delete_repo", lambda **_kwargs: (_ for _ in ()).throw(OSError("bad")))
    with pytest.raises(OSError):
        manager.delete_repo()
    assert "accuracy" in manager.generate_model_card("Model", "Description", {"accuracy": 1})
    assert hub.create_hub_manager("owner/model").repo_id == "owner/model"


def test_safe_system_archives_gpu_and_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert system._is_within_directory(tmp_path, tmp_path / "safe")
    tar_path = tmp_path / "archive.tar"
    with tarfile.open(tar_path, "w") as archive:
        source = tmp_path / "source"
        source.write_text("text")
        archive.add(source, arcname="safe.txt")
    assert system.safe_extract_tar(tar_path, tmp_path / "tar-out") == tmp_path / "tar-out"
    with tarfile.open(tar_path, "w") as archive:
        info = tarfile.TarInfo("../escape")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="path"):
        system.safe_extract_tar(tar_path, tmp_path / "unsafe")

    zip_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("safe.txt", "text")
    assert system.safe_extract_zip(zip_path, tmp_path / "zip-out") == tmp_path / "zip-out"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("../escape", "x")
    with pytest.raises(ValueError, match="path"):
        system.safe_extract_zip(zip_path, tmp_path / "unsafe-zip")

    monkeypatch.setattr(system.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        system.verify_and_setup_gpu()
    assert not system.check_gpu_availability()
    monkeypatch.setattr(system.sys, "base_prefix", system.sys.prefix + "-base")
    assert system.check_virtual_environment()
    monkeypatch.setattr(system.sys, "base_prefix", system.sys.prefix)
    assert not system.check_virtual_environment()
    monkeypatch.setattr(system.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(system.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(system.torch.cuda, "get_device_name", lambda _i: "gpu")
    monkeypatch.setattr(
        system.torch.cuda,
        "get_device_properties",
        lambda _i: SimpleNamespace(total_memory=2_000_000_000),
    )
    monkeypatch.setattr(system.torch, "randn", lambda *_a, **_k: object())
    assert system.check_gpu_availability()
    assert system.verify_and_setup_gpu() == "cuda"
    monkeypatch.setattr(
        system.torch, "randn", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("oom"))
    )
    assert not system.check_gpu_availability()
    monkeypatch.setattr(system, "get_cpu_info", lambda: {"brand_raw": "cpu"})
    monkeypatch.setattr(system.psutil, "cpu_freq", lambda: SimpleNamespace(current=3000))
    info = system.get_system_info()
    assert info["gpu_available"]


def test_training_utilities(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = SimpleNamespace(state_dict=lambda: {"weight": 1}, load_state_dict=lambda _state: None)
    monkeypatch.setattr(
        training.torch, "save", lambda state, path: Path(path).write_text(str(state))
    )
    monkeypatch.setattr(training.torch, "load", lambda *_a, **_k: {"weight": 1})
    model_path = tmp_path / "best.pt"
    assert training.save_best_model(model, 2, 1, model_path)
    assert not training.save_best_model(model, 1, 2, model_path)
    training.load_best_model_for_testing(model, model_path)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    training.save_training_history(1, 2, 3, 4, 5, history)
    metrics = training.collect_training_metrics(1, 2, 3, 4, 5)
    assert metrics["train_acc"] == 3
    config = SimpleNamespace(to_dict=lambda: {"epochs": 1})
    result_path = tmp_path / "results.json"
    training.save_training_results(config, 1, 2, 3, history, result_path)
    assert json.loads(result_path.read_text())["best_val_acc"] == 1
    training.create_results_directory(tmp_path / "nested")
