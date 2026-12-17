import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import typer
from typer.testing import CliRunner

from src.lib import checkpoint, cli, datasets, font_alignment, optimization
from src.lib.experiment_runtime import EvaluationBatch


def test_datasets_and_router_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    samples = [
        {"image": np.ones((4, 4), dtype=np.uint8), "label": 1, "metadata": {"x": 1}},
        (torch.ones(4, 4), 2),
    ]
    dataset = datasets.KanjiDataset(samples, image_size=8)
    assert dataset[0][0].shape == (1, 8, 8) and dataset[1][1] == 2
    with pytest.raises(TypeError):
        datasets.KanjiDataset([object()])[0]
    with pytest.raises(ValueError):
        datasets.KanjiDataset([(torch.ones(2, 3, 4, 5), 1)])[0]
    with pytest.raises(ValueError):
        datasets._image_to_tensor(torch.ones(2, 3, 4, 5), None)
    with pytest.raises(ValueError):
        datasets._array_to_tensor(np.ones(3), None)
    assert datasets._array_to_tensor(np.ones((2, 2, 3)), 4).shape == (3, 4, 4)

    research = datasets.ResearchDataset(np.ones((2, 4, 4)), np.array([0, 1]), 8)
    assert research[0][0].shape == (1, 8, 8)
    research = datasets.ResearchDataset(
        np.ones((2, 4, 4)),
        np.array([0, 1]),
        trajectories=np.ones((2, 3, 2)),
        trajectory_lengths=np.array([3, 2]),
    )
    assert research[1]["trajectories"].shape == (3, 2)
    with pytest.raises(ValueError):
        datasets.ResearchDataset(np.ones((1, 2, 2)), np.array([1, 2]))
    with pytest.raises(ValueError):
        datasets.ResearchDataset(
            np.ones((1, 2, 2)), np.array([1]), trajectories=np.ones((1, 2, 2))
        )[0]
    synthetic = datasets.create_synthetic_kanji_dataset(10, 3, 4, 1)
    assert sum(len(split) for split in synthetic.values()) == 10

    chunks = tmp_path / "chunks"
    chunks.mkdir()
    np.savez(
        chunks / "a.npz",
        X=np.ones((4, 2, 2)),
        y=np.array([0, 1, 0, 1]),
        trajectories=np.ones((4, 2, 2)),
        trajectory_lengths=np.array([2, 1, 2, 1]),
    )
    loader = datasets.KanjiDatasetLoader("chunks", tmp_path, image_size=4)
    assert loader.load_dataset()["trajectories"].shape == (4, 2, 2)
    assert len(next(iter(loader.get_dataloader("train", batch_size=2)))) == 4
    assert loader.get_dataloader("test", batch_size=1)
    assert loader.get_dataloader("validation", shuffle=False)
    with pytest.raises(ValueError):
        loader.get_dataloader("bad")
    research_loader = datasets.ResearchDatasetLoader("missing", tmp_path)
    with pytest.raises(FileNotFoundError):
        research_loader.load_dataset()
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        datasets.KanjiDatasetLoader("empty", tmp_path).load_dataset()
    assert datasets.load_chunked_dataset(chunks)[0].shape[0] == 4
    bad_chunks = tmp_path / "bad"
    bad_chunks.mkdir()
    np.savez(bad_chunks / "bad.npz", X=np.ones((1, 2)))
    with pytest.raises(ValueError):
        datasets.load_chunked_dataset(bad_chunks)
    with pytest.raises(FileNotFoundError):
        datasets.load_chunked_dataset(tmp_path / "none")
    monkeypatch.setattr(
        "src.lib.dataset_router.DatasetRouter.create_loader",
        lambda _self, *_a, **_k: loader,
    )
    assert datasets.create_dataset_loader("chunks", str(tmp_path)) is loader


def test_checkpoint_all_loading_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manager = checkpoint.CheckpointManager(str(tmp_path / "checkpoints"), "cnn", 2)
    model = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    for epoch in range(3):
        manager.save_checkpoint(epoch, model, optimizer, scheduler, {"loss": epoch}, epoch == 2)
    assert manager.find_latest_checkpoint().name.endswith("002.pt")
    assert len(manager.list_all_checkpoints()) == 3
    manager.cleanup_old_checkpoints(2)
    assert len(manager.list_all_checkpoints()) == 2
    assert manager.get_checkpoint_info()["best_checkpoint"]
    loaded_epoch, loaded_metrics = manager.load_checkpoint(
        manager.find_latest_checkpoint(), model, optimizer, scheduler
    )
    assert loaded_epoch == 2 and loaded_metrics["loss"] == 2
    monkeypatch.setattr(
        checkpoint.torch,
        "load",
        lambda *a, **kwargs: (
            (_ for _ in ()).throw(OSError("bad"))
            if kwargs["weights_only"]
            else {"epoch": 4, "model_state_dict": model.state_dict(), "metrics": {"x": 1}}
        ),
    )
    assert manager.load_checkpoint(Path("x"), model, None, None, True)[0] == 4
    monkeypatch.undo()

    assert manager.load_checkpoint_for_training(
        model, optimizer, scheduler, "cpu", args_no_checkpoint=True
    ) == (0, {})
    explicit = manager.find_latest_checkpoint()
    assert (
        manager.load_checkpoint_for_training(model, optimizer, scheduler, "cpu", str(explicit))[0]
        == 3
    )
    assert manager.load_checkpoint_for_training(
        model, optimizer, scheduler, "cpu", str(tmp_path / "missing")
    ) == (0, {})
    assert manager.load_checkpoint_for_training(model, optimizer, scheduler, "cpu")[0] == 3
    assert manager.find_and_load_latest_checkpoint(model, optimizer, scheduler)[1] == 3
    monkeypatch.setattr(
        manager, "load_checkpoint", lambda *_a, **_k: (_ for _ in ()).throw(OSError("bad"))
    )
    assert manager.find_and_load_latest_checkpoint(model, optimizer)[1] == 0
    empty = checkpoint.CheckpointManager(str(tmp_path / "empty"), "cnn")
    assert empty.find_and_load_latest_checkpoint(model, optimizer) == (None, 0)
    (empty.approach_dir / "checkpoint_epoch_no.pt").write_bytes(b"x")
    assert empty.find_latest_checkpoint().name == "checkpoint_epoch_no.pt"
    parser = argparse.ArgumentParser()
    checkpoint.setup_checkpoint_arguments(parser, "cnn")
    args = parser.parse_args([])
    assert args.checkpoint_dir.endswith("cnn/checkpoints")


def test_optimization_factories_and_persistence(tmp_path: Path):
    model = nn.Linear(2, 2)
    config = SimpleNamespace(
        learning_rate=0.01,
        optimizer="adamw",
        scheduler="cosine",
        epochs=2,
        weight_decay=0.1,
    )
    for name, expected in (
        ("adamw", torch.optim.AdamW),
        ("adam", torch.optim.Adam),
        ("sgd", torch.optim.SGD),
        ("bad", torch.optim.AdamW),
    ):
        config.optimizer = name
        assert isinstance(optimization.get_optimizer(model, config, 0.02), expected)
    config.scheduler = "step"
    optimizer = optimization.get_optimizer(model, config)
    assert isinstance(
        optimization.get_scheduler(optimizer, config, 3), torch.optim.lr_scheduler.StepLR
    )
    config.scheduler = "exponential"
    assert isinstance(
        optimization.get_scheduler(optimizer, config, 3), torch.optim.lr_scheduler.ExponentialLR
    )
    config.scheduler = "bad"
    assert isinstance(
        optimization.get_scheduler(optimizer, config, 3), torch.optim.lr_scheduler.CosineAnnealingLR
    )
    config.scheduler = "cosine"
    optimization.save_config(SimpleNamespace(to_dict=lambda: {"x": 1}), str(tmp_path))
    optimization.save_config({"x": 2}, str(tmp_path), "dict.json")
    optimization.save_config(SimpleNamespace(x=3), str(tmp_path), "object.json")
    assert optimization.load_config_from_json(str(tmp_path / "config.json")) == {"x": 1}


def test_font_alignment_and_cli_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError):
        font_alignment.MMDLoss(())
    loss = font_alignment.MMDLoss()
    value = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert loss(value, value).item() >= 0
    with pytest.raises(ValueError):
        loss(value, torch.ones(3, 2))

    font = tmp_path / "font.ttf"
    font.write_bytes(b"font")
    monkeypatch.setattr(
        font_alignment.ImageFont,
        "truetype",
        lambda *_a, **_k: object(),
    )
    draw = SimpleNamespace(textbbox=lambda *_a, **_k: (0, 0, 1, 1), text=lambda *_a, **_k: None)
    monkeypatch.setattr(font_alignment, "ImageDraw", SimpleNamespace(Draw=lambda _image: draw))
    renderer = font_alignment.FontRenderer(font, {1: "漢"}, image_size=8, padding=1)
    assert renderer.render(1).shape == (1, 8, 8)
    assert renderer.render(1).shape == (1, 8, 8)
    with pytest.raises(KeyError):
        renderer.render(9)
    with pytest.raises(FileNotFoundError):
        font_alignment.FontRenderer(tmp_path / "missing", {})
    references = font_alignment.FontReferenceDataset([(torch.ones(1, 8, 8), 1)], renderer)
    assert references[0]["labels"] == 1 and len(references) == 1
    with pytest.raises(TypeError):
        font_alignment.FontReferenceDataset([object()], renderer)[0]

    model = nn.Sequential(nn.Flatten(), nn.Linear(64, 2))
    model.forward_features = lambda image: image.flatten(1)
    classifier = font_alignment.FontAlignmentClassifier(model, 0.5)
    batch = EvaluationBatch(
        torch.ones(2, 1, 8, 8),
        torch.tensor([0, 1]),
        reference_images=torch.ones(2, 1, 8, 8),
    )
    assert "font_mmd" in classifier(batch).auxiliary_losses
    assert not classifier(EvaluationBatch(batch.images, batch.labels)).auxiliary_losses
    with pytest.raises(TypeError):
        font_alignment.FontAlignmentClassifier(nn.Identity())
    classifier.model = nn.Identity()
    with pytest.raises(TypeError):
        classifier._project_features(batch.images)

    app = cli.create_app()
    cli.add_training_command(app, "cnn")
    runner = CliRunner()
    result = runner.invoke(
        app, ["train", "--epochs", "1", "--checkpoint-dir", str(tmp_path / "ckpt")]
    )
    assert result.exit_code == 0 and (tmp_path / "ckpt").exists()
    assert cli.validate_path(tmp_path)
    with pytest.raises(typer.Exit):
        cli.validate_path(tmp_path / "missing")
    with pytest.raises(typer.Exit):
        cli.validate_path(tmp_path / "missing" / "file", False)
    monkeypatch.setattr(cli.typer, "confirm", lambda _message: True)
    assert cli.confirm("continue")
    monkeypatch.setattr(cli.typer, "confirm", lambda _message: False)
    assert not cli.confirm("continue", False)
    with pytest.raises(typer.Exit):
        cli.confirm("continue")
    cli.echo_success("ok")
    cli.echo_info("ok")
    cli.echo_error("bad")
    with cli.CLIContext("x"):
        pass
    with pytest.raises(RuntimeError):
        with cli.CLIContext("bad"):
            raise RuntimeError("bad")
