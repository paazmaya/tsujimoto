import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.lib import (
    character_mapping,
    character_structure,
    conversion,
    experiment_runtime,
    onnx_analysis,
    setup_verification,
)


def test_onnx_analyzer_all_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"x")

    def dim(value):
        return SimpleNamespace(dim_value=value)

    tensor_type = SimpleNamespace(shape=SimpleNamespace(dim=[dim(2), dim(0)]), elem_type=1)

    def value(name):
        return SimpleNamespace(name=name, type=SimpleNamespace(tensor_type=tensor_type))

    node = SimpleNamespace(
        name="node",
        op_type="Conv",
        input=["x"],
        output=["y"],
        attribute=[SimpleNamespace(name="kernel")],
    )
    model = SimpleNamespace(
        graph=SimpleNamespace(
            input=[value("x")],
            output=[value("y")],
            node=[node],
            initializer=[SimpleNamespace(name="w", dims=[2, 3], data_type=10)],
        ),
        ir_version=8,
        producer_name="test",
        opset_import=[SimpleNamespace(domain="", version=17)],
    )
    monkeypatch.setattr(onnx_analysis, "ONNX_AVAILABLE", True)
    monkeypatch.setattr(onnx_analysis.onnx, "load", lambda _path: model)
    analyzer = onnx_analysis.ONNXModelAnalyzer(str(model_path))
    info = analyzer.get_model_info()
    assert info["operations"]["by_type"]["Conv"]["attributes"] == ["kernel"]
    analyzer.print_summary()
    output = tmp_path / "nested" / "analysis.json"
    analyzer.save_analysis(str(output))
    assert json.loads(output.read_text())["nodes"]["count"] == 1
    assert analyzer._get_tensor_type_name(99) == "unknown(99)"
    assert analyzer._make_json_serializable({"set": {"x"}, "tuple": (1,)}) == {
        "set": ["x"],
        "tuple": [1],
    }
    analyzer.info = {}
    model.opset_import = iter(())
    assert analyzer._get_opset_version() is None
    monkeypatch.setattr(
        onnx_analysis.onnx, "load", lambda _path: (_ for _ in ()).throw(OSError("bad"))
    )
    with pytest.raises(OSError):
        onnx_analysis.ONNXModelAnalyzer(str(model_path))
    monkeypatch.setattr(onnx_analysis, "ONNX_AVAILABLE", False)
    with pytest.raises(ImportError):
        onnx_analysis.ONNXModelAnalyzer(str(model_path))
    with pytest.raises(FileNotFoundError):
        monkeypatch.setattr(onnx_analysis, "ONNX_AVAILABLE", True)
        onnx_analysis.ONNXModelAnalyzer(str(tmp_path / "missing.onnx"))
    assert onnx_analysis.PoolingComparisonAnalyzer.analyze_pooling_differences()
    assert onnx_analysis.PoolingComparisonAnalyzer.get_onnx_pooling_operations()
    assert onnx_analysis.PoolingComparisonAnalyzer.explain_onnx_compatibility()


def test_conversion_all_formats_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_file = tmp_path / "model.pt"
    model_file.write_bytes(b"x")
    assert len(conversion.get_model_date(str(model_file))) == 10
    monkeypatch.setattr(
        conversion.os.path, "getmtime", lambda _p: (_ for _ in ()).throw(OSError("bad"))
    )
    assert len(conversion.get_model_date(str(model_file))) == 10
    assert conversion.get_model_date(str(tmp_path / "missing"))

    quantized = torch.quantize_per_tensor(torch.tensor([[1.0]]), 1.0, 0, torch.qint8)
    dequantized = conversion.dequantize_state_dict({"q": quantized, "x": torch.ones(1)})
    assert not dequantized["q"].is_quantized
    state = {"classifier.4.weight": torch.ones(3, 2), "head.weight": torch.ones(4, 2)}
    assert conversion.infer_num_classes_from_state_dict(state) == 3
    assert conversion.infer_num_classes_from_state_dict({"head.weight": torch.ones(4, 2)}) == 4
    assert conversion.infer_num_classes_from_state_dict({}) == 3036
    (tmp_path / "cnn_config.json").write_text('{"num_classes": 7}')
    assert conversion.load_num_classes_from_config(str(model_file), "cnn") == 7
    (tmp_path / "cnn_config.json").write_text("bad")
    assert conversion.load_num_classes_from_config(str(model_file), "cnn") == 3036

    fake = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 3))
    monkeypatch.setattr(
        conversion.torch, "load", lambda *_a, **_k: {"state_dict": fake.state_dict()}
    )
    monkeypatch.setattr(conversion, "infer_num_classes_from_state_dict", lambda *_a, **_k: 3)
    with pytest.raises(ValueError):
        conversion.load_model_checkpoint(str(model_file), "missing", num_classes=3)
    loaded, classes, info = conversion.load_model_checkpoint(str(model_file), "cnn", num_classes=3)
    assert classes == 3 and not info["is_quantized"]
    monkeypatch.setattr(
        conversion.torch,
        "load",
        lambda *_a, **kwargs: (
            (_ for _ in ()).throw(OSError("unsafe"))
            if kwargs["weights_only"]
            else fake.state_dict()
        ),
    )
    conversion.load_model_checkpoint(str(model_file), "cnn", 3, allow_unsafe_weights=True)
    with pytest.raises(FileNotFoundError):
        conversion.load_model_checkpoint(str(tmp_path / "missing"), "cnn")

    assert conversion.calculate_model_size(fake, True) > 0
    assert conversion.calculate_compression_ratio(0, 1) == (0.0, 0.0)
    assert conversion.quantize_tensor_to_q4(torch.zeros(3))[0] == b"\x00\x00"
    assert conversion.quantize_tensor_to_q4(torch.tensor([0.0, 1.0, 2.0]))[2] == 0
    assert conversion.quantize_tensor_to_q8(torch.zeros(2))[0] == b"\x00\x00"
    assert len(conversion.quantize_tensor_to_f16(torch.ones(2))[0]) == 4
    assert conversion.format_export_filename("x", "date", "f32") == "x_date"
    assert conversion.format_export_filename("x", "date", "int8") == "x_date_int8"
    conversion.log_conversion_summary(100, 50, "cnn", "onnx")

    output = tmp_path / "saved" / "model.pt"
    path, size = conversion.save_model_with_metadata(
        fake, str(output), {"model_type": "cnn"}, {"extra": True}
    )
    assert Path(path).exists() and size > 0

    quantized_state, metadata = conversion.quantize_state_dict_int8(
        {"linear.weight": torch.tensor([[1.0, 0.0]]), "bias": torch.ones(1), "x": torch.ones(1)}
    )
    assert metadata["num_tensors"] == 1 and "linear.weight_scale" in quantized_state
    monkeypatch.setattr(
        conversion.torch.quantization, "quantize_dynamic", lambda model, _mods, dtype: model
    )
    quantized_model, original, converted = conversion.quantize_model_int8(fake, "cpu")
    assert original > 0 and converted > 0

    bnb = SimpleNamespace(
        nn=SimpleNamespace(
            Linear4bit=lambda in_f, out_f, **kwargs: torch.nn.Linear(
                in_f, out_f, kwargs.get("bias", True)
            )
        )
    )
    monkeypatch.setitem(sys.modules, "bitsandbytes", bnb)
    monkeypatch.setitem(sys.modules, "bitsandbytes.nn", bnb.nn)
    model = torch.nn.Sequential(
        torch.nn.Sequential(torch.nn.Linear(2, 2)), *[torch.nn.Linear(2, 2) for _ in range(6)]
    )
    assert conversion.quantize_model_4bit_nf4(model, "cpu")
    assert conversion.quantize_model_4bit_fp4(torch.nn.Linear(2, 2), "cpu")
    assert conversion.quantize_model_bfloat16(torch.nn.Linear(2, 2))
    monkeypatch.setattr(conversion, "quantize_model_int8", lambda model, device: (model, 1, 1))
    monkeypatch.setattr(conversion, "quantize_model_4bit_nf4", lambda model, device: model)
    monkeypatch.setattr(conversion, "quantize_model_4bit_fp4", lambda model, device: model)
    monkeypatch.setattr(conversion, "quantize_model_bfloat16", lambda model: model)
    for quant in ("int8", "4bit_nf4", "4bit_fp4", "bfloat16", "none"):
        assert conversion.quantize_model(fake, quant, "cpu")[1]["quantization_format"] == quant
    with pytest.raises(ValueError):
        conversion.quantize_model(fake, "bad")
    monkeypatch.setattr(
        conversion, "quantize_model_int8", lambda *_a, **_k: (_ for _ in ()).throw(ImportError("x"))
    )
    with pytest.raises(ImportError):
        conversion.quantize_model(fake, "int8")


def test_character_mapping_all_paths(tmp_path: Path):
    converter = character_mapping.JISConverter()
    assert converter.jis_to_unicode("2421") == "ぁ"
    assert converter.jis_to_unicode("2521") == "ァ"
    assert converter.jis_to_unicode(0x3021)
    assert converter.jis_to_unicode("zzzz").startswith("[UNK")
    for char in ("あ", "ア", "漢", "x"):
        assert converter.estimate_stroke_count(char) >= 1
        assert converter.get_character_type(char)
    assert converter.estimate_stroke_count("ab") == 1
    assert converter.get_character_type("ab") == "other"

    metadata = tmp_path / "metadata.json"
    metadata.write_text(json.dumps({"jis_to_class": {"2421": 1, "2521": 2}}))
    generator = character_mapping.CharacterMappingGenerator()
    output = tmp_path / "output"
    mapping, reverse = generator.generate_from_metadata(metadata, output)
    assert mapping and reverse and len(list(output.iterdir())) == 2
    with pytest.raises(FileNotFoundError):
        generator.generate_from_metadata(tmp_path / "missing.json")
    metadata.write_text("{}")
    with pytest.raises(KeyError):
        generator.generate_from_metadata(metadata)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "src.lib.datasets.load_chunked_dataset",
        lambda _path: (np.zeros((4, 1)), np.array([1, 2, 3])),
    )
    try:
        data_dir = tmp_path / "data"
        combined = data_dir / "combined_all_etl"
        combined.mkdir(parents=True)
        (combined / "metadata.json").write_text(json.dumps({"jis_to_class": {"2421": 1}}))
        complete, reverse = generator.generate_complete_mapping(
            str(data_dir), tmp_path / "complete"
        )
        assert complete[2] == "[CLASS:2]" and reverse
        (combined / "metadata.json").write_text("bad")
        generator.generate_complete_mapping(str(data_dir), tmp_path / "complete-bad")
        metadata.write_text(json.dumps({"jis_to_class": {"2421": 1}}))
        enriched = generator.generate_with_stroke_info(metadata, tmp_path / "strokes")
        assert enriched["statistics"]["hiragana_count"] == 1
    finally:
        monkeypatch.undo()


def test_character_structure_validation_and_encoding(tmp_path: Path):
    source = tmp_path / "structures.json"
    source.write_text(
        json.dumps({"characters": {"漢": ["氵", "更"]}, "class_to_character": {"1": "漢"}})
    )
    provider = character_structure.CharacterStructureProvider(source)
    tokens, mask = provider.encode(["漢"], 3)
    assert tokens.shape == (1, 3) and mask.sum().item() == 2
    assert provider.vocab_size == 3 and provider.token_frequencies().sum().item() > 0
    assert provider.encode_classes(torch.tensor([1]))[0].shape == (1, 2)
    with pytest.raises(KeyError):
        provider.encode_classes(torch.tensor([9]))
    with pytest.raises(FileNotFoundError):
        character_structure.CharacterStructureProvider(tmp_path / "missing")
    for payload in (
        [],
        {"characters": {"漢": []}},
        {"characters": {"漢": ["x"]}, "class_to_character": []},
        {"characters": {"漢": ["x"]}, "class_to_character": {"1": "無"}},
    ):
        source.write_text(json.dumps(payload))
        with pytest.raises((ValueError, AttributeError)):
            character_structure.CharacterStructureProvider(source)


def test_experiment_runtime_and_setup_gaps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(experiment_runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(experiment_runtime.torch.cuda, "manual_seed_all", lambda _seed: None)
    experiment_runtime.seed_everything(1)
    monkeypatch.setattr(experiment_runtime.torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(experiment_runtime.torch.cuda, "is_available", lambda: False)
    assert str(experiment_runtime.resolve_device("auto")) == "mps"
    assert str(experiment_runtime.resolve_device("cpu")) == "cpu"
    tensor = torch.tensor([[1.0, 2.0]])
    output = experiment_runtime.normalize_model_output(
        {"logits": tensor, "auxiliary_losses": {"a": tensor}, "diagnostics": {"d": tensor}}
    )
    assert output.auxiliary_losses
    assert experiment_runtime.normalize_model_output(output) is output
    with pytest.raises(ValueError):
        experiment_runtime.normalize_model_output({})
    with pytest.raises(TypeError):
        experiment_runtime.normalize_model_output(object())
    batch = experiment_runtime.normalize_batch({"images": tensor, "labels": torch.tensor([1])})
    assert experiment_runtime.normalize_batch(batch) is batch
    assert experiment_runtime.normalize_batch((tensor, torch.tensor([1]))).images is tensor
    assert (
        experiment_runtime.normalize_batch((tensor, tensor, tensor, torch.tensor([1]))).trajectories
        is tensor
    )
    assert (
        experiment_runtime.normalize_batch((tensor, tensor, torch.tensor([1]))).trajectories
        is tensor
    )
    with pytest.raises(ValueError):
        experiment_runtime.normalize_batch((tensor,))
    with pytest.raises(TypeError):
        experiment_runtime.normalize_batch(object())
    moved = experiment_runtime.move_batch_to_device(batch, "cpu")
    assert str(moved.images.device) == "cpu"
    metrics = experiment_runtime.ClassificationMetrics(2, (1, 5))
    metrics.update(torch.tensor([[2.0, 1.0]]), torch.tensor([0]))
    assert metrics.compute()["samples"] == 1 and metrics.per_class()["support"] == [1, 0]
    with pytest.raises(ValueError):
        experiment_runtime.ClassificationMetrics(2).compute()
    loss = experiment_runtime.ComponentLoss()(
        experiment_runtime.ModelOutput(tensor, auxiliary_losses={"aux": tensor.mean()}),
        torch.tensor([1]),
        {"aux": 0.5},
    )
    assert loss[1]
    assert experiment_runtime.file_fingerprint(__file__)
    resource = tmp_path / "resource"
    resource.write_text("x")
    config = SimpleNamespace(
        structure_path=str(resource),
        class_mapping_path="",
        font_paths=[resource],
        enabled_enhancements=["x"],
    )
    monkeypatch.setattr(experiment_runtime.shutil, "which", lambda _name: None)
    manifest = experiment_runtime.build_run_manifest(
        config, dataset_name="d", split_fingerprint="s", device="cpu"
    )
    assert manifest["resources"]
    assert experiment_runtime.write_json(tmp_path / "nested" / "x.json", {"x": 1}).exists()

    verifier = setup_verification.SetupVerifier(data_dir=str(tmp_path), verbose=False)
    assert isinstance(verifier.verify_python_version(), bool)
    assert not verifier.verify_python_version((99, 0))
    assert verifier.verify_python_version()
    monkeypatch.setattr(
        setup_verification.sys, "base_prefix", setup_verification.sys.prefix + "-base"
    )
    assert verifier.verify_virtual_environment()
    monkeypatch.setattr(setup_verification.importlib.util, "find_spec", lambda _name: None)
    assert not any(verifier.verify_dependencies(["missing"]).values())
    monkeypatch.setattr(setup_verification.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(setup_verification.torch.backends.mps, "is_available", lambda: True)
    assert verifier.verify_gpu_setup()["device_type"] == "mps"
    monkeypatch.setattr(setup_verification.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(setup_verification.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(setup_verification.torch.cuda, "get_device_name", lambda _i: "gpu")
    monkeypatch.setattr(
        setup_verification.torch.cuda,
        "get_device_properties",
        lambda _i: SimpleNamespace(total_memory=1e9),
    )
    monkeypatch.setattr(setup_verification.torch, "zeros", lambda *_a, **_k: object())
    assert verifier.verify_gpu_setup()["allocation_test_passed"]
    monkeypatch.setattr(
        setup_verification.torch,
        "zeros",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("oom")),
    )
    assert not verifier.verify_gpu_setup()["allocation_test_passed"]
    monkeypatch.setattr(setup_verification.shutil, "disk_usage", lambda _p: (100, 50, 50))
    verifier.verify_system_resources()
    assert verifier.verify_dataset_structure()["dataset_found"] is False
    dataset = tmp_path / "etl9g"
    dataset.mkdir()
    (tmp_path / "metadata.json").write_text("{}")
    (dataset / "chunk_info.json").write_text('{"chunks": []}')
    (tmp_path / "character_mapping.json").write_text("{}")
    np.savez(dataset / "sample_chunk_0.npz", x=np.array([1]))
    assert verifier.verify_etl9g_datasets()["sample_data_loadable"]
    (dataset / "chunk_info.json").write_text("bad")
    verifier.verify_etl9g_datasets()
    assert verifier.estimate_training_time()
    monkeypatch.setattr(verifier, "verify_python_version", lambda: True)
    monkeypatch.setattr(verifier, "verify_virtual_environment", lambda: True)
    monkeypatch.setattr(verifier, "verify_dependencies", lambda: {"x": True})
    monkeypatch.setattr(verifier, "verify_gpu_setup", lambda: {"device_type": "cpu"})
    monkeypatch.setattr(verifier, "verify_system_resources", dict)
    monkeypatch.setattr(
        verifier,
        "verify_dataset_structure",
        lambda: {"dataset_found": True, "primary_dataset": "etl9g"},
    )
    monkeypatch.setattr(verifier, "verify_etl9g_datasets", dict)
    monkeypatch.setattr(verifier, "verify_training_scripts", dict)
    monkeypatch.setattr(verifier, "estimate_training_time", lambda: {"cpu": "1"})
    assert verifier.run_all_checks()["all_ok"]
    assert setup_verification.verify_python_version()
    assert setup_verification.verify_dependencies(["torch"])
    assert setup_verification.verify_gpu_setup()
    assert setup_verification.verify_system_resources()
    assert setup_verification.verify_etl9g_datasets(str(tmp_path))
