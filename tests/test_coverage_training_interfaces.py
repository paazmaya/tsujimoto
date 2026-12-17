from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.lib import base_trainer, lightning_module


class Classifier(nn.Module):
    def __init__(self, outputs=3):
        super().__init__()
        self.linear = nn.Linear(4, outputs)

    def forward(self, value):
        return self.linear(value.flatten(1)[:, :4])


def _config(**kwargs):
    values = {
        "epochs": 2,
        "batch_size": 2,
        "learning_rate": 0.01,
        "weight_decay": 0.001,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "scheduler_t_max": 2,
        "restoration_enabled": False,
        "structure_agreement_weight": 0.5,
        "stroke_loss_weight": 1.0,
        "radical_loss_weight": 1.0,
        "character_loss_weight": 1.0,
        "max_strokes": 2,
    }
    values.update(kwargs)
    return SimpleNamespace(**values)


def _disable_log(module):
    module.log = lambda *_args, **_kwargs: None


def test_base_lightning_module_all_interfaces():
    model = Classifier()
    config = _config()
    module = lightning_module.KanjiRecognitionLightningModule(model, config, freeze_backbone=True)
    _disable_log(module)
    batch = (torch.ones(2, 1, 2, 2), torch.tensor([0, 1]))
    assert module(batch[0]).shape == (2, 3)
    assert module.training_step(batch, 0).ndim == 0
    module.validation_step(batch, 0)
    module.test_step(batch, 0)
    module.on_train_start()
    module.on_train_end()
    module.on_validation_epoch_end()
    assert module.configure_optimizers()["optimizer"]
    config.optimizer = "sgd"
    config.scheduler = "step"
    assert module.configure_optimizers()["lr_scheduler"]["scheduler"]
    config.optimizer = "bad"
    with pytest.raises(ValueError):
        module.configure_optimizers()
    config.optimizer = "adamw"
    config.scheduler = "bad"
    with pytest.raises(ValueError):
        module.configure_optimizers()


def test_research_lightning_modules_all_steps():
    config = _config()
    batch = (torch.ones(2, 1, 2, 2), torch.tensor([0, 1]))
    backbone = Classifier()
    retriever = nn.Linear(4, 3)
    glhpn = lightning_module.GLHPNLightningModule(backbone, retriever, config)
    _disable_log(glhpn)
    glhpn.training_step(batch, 0)
    glhpn.validation_step(batch, 0)
    assert glhpn.configure_optimizers()["optimizer"]

    dtr = nn.Module()
    dtr.classifier = nn.Linear(4, 3)
    dtr.forward = lambda value: {
        "text_logits": dtr.classifier(value.flatten(1)[:, :4]).unsqueeze(1)
    }
    dtrnet = lightning_module.DTRNetLightningModule(dtr, config)
    _disable_log(dtrnet)
    dtrnet.training_step(batch, 0)
    dtrnet.validation_step(batch, 0)
    assert dtrnet.configure_optimizers()["optimizer"]

    degradation = nn.Module()
    degradation.forward = lambda value, severity: value
    restoration = nn.Module()
    restoration.forward = lambda value: {"restored": value}
    degraded = lightning_module.DegradationAwareLightningModule(
        backbone, degradation, restoration, config
    )
    _disable_log(degraded)
    degraded.training_step(batch, 0)
    degraded.validation_step(batch, 0)
    config.restoration_enabled = True
    degraded.training_step(batch, 0)
    degraded.configure_optimizers()

    hybrid = nn.Module()
    hybrid.linear = nn.Linear(4, 3)
    hybrid.forward = lambda image_feat, traj: {"logits": hybrid.linear(image_feat[:, :4])}
    trajectory_batch = (
        torch.ones(2, 1, 8, 8),
        torch.ones(2, 3, 2),
        torch.tensor([0, 1]),
    )
    traj = lightning_module.TrajectoryLightningModule(hybrid, config)
    _disable_log(traj)
    traj.training_step(trajectory_batch, 0)
    traj.validation_step(trajectory_batch, 0)
    traj.configure_optimizers()

    class Encoder(nn.Module):
        def __init__(self, direct=False):
            super().__init__()
            self.linear = nn.Linear(4, 4)
            self.direct = direct

        def forward(self, value):
            embedding = self.linear(value.flatten(1)[:, :4])
            return embedding if self.direct else {"embedding": embedding}

    encoders = {
        "stroke": Encoder(),
        "radical": Encoder(),
        "character": Encoder(),
        "text": Encoder(True),
    }

    def contrastive(left, right):
        return (left - right).pow(2).mean()

    granular = lightning_module.MultiGranularLightningModule(encoders, contrastive, config)
    _disable_log(granular)
    granular_batch = (
        torch.ones(2, 1, 2, 2),
        torch.ones(2, 1, 2, 2),
        torch.ones(2, 1, 2, 2),
        torch.ones(2, 1, 2, 2),
        torch.tensor([0, 1]),
    )
    granular.training_step(granular_batch, 0)
    granular.validation_step(granular_batch, 0)
    granular.configure_optimizers()

    pipeline = nn.Module()
    pipeline.linear = nn.Linear(4, 3)
    pipeline.forward = lambda images, return_intermediate=False: {
        "logits": pipeline.linear(images.flatten(1)[:, :4])
    }
    trainer = nn.Module()
    trainer.forward = lambda **kwargs: {
        "total_loss": torch.tensor(2.0, requires_grad=True),
        "detection_loss": torch.tensor(0.5),
        "restoration_loss": torch.tensor(0.5),
        "classification_loss": torch.tensor(1.0),
    }
    restoration_module = lightning_module.RestorationPipelineLightningModule(
        pipeline, trainer, config
    )
    _disable_log(restoration_module)
    restore_batch = (batch[0], object(), batch[0], batch[1])
    restoration_module.training_step(restore_batch, 0)
    restoration_module.validation_step(restore_batch, 0)
    assert restoration_module.configure_optimizers()["optimizer"]


def test_manual_trainers_all_paths(tmp_path, monkeypatch):
    model = Classifier()
    loader = [(torch.ones(2, 1, 2, 2), torch.tensor([0, 1]))]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    trainer = base_trainer.CNNTrainer(
        model, loader, loader, optimizer, checkpoint_dir=str(tmp_path / "cnn"), num_classes=3
    )
    assert trainer.process_batch(loader[0])["total"] == 2
    assert trainer.train_epoch()[1] >= 0
    assert trainer.validate()[1] >= 0
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    trainer.set_scheduler(scheduler)
    history = trainer.train(2, early_stopping=False)
    assert len(history["train_loss"]) == 2
    saved = trainer.save_checkpoint(True)
    trainer.load_checkpoint(saved)
    assert trainer.load_best_model() is model
    history_path = trainer.save_training_history(str(tmp_path / "history.json"))
    assert history_path.endswith(".json")

    for trainer_type in (base_trainer.RNNTrainer, base_trainer.HierCodeTrainer):
        current = trainer_type(
            model, loader, loader, optimizer, checkpoint_dir=str(tmp_path / trainer_type.__name__)
        )
        assert current.get_loss_fn()

    vit = base_trainer.ViTTrainer(
        Classifier(),
        loader,
        loader,
        torch.optim.SGD(Classifier().parameters(), lr=0.1),
        checkpoint_dir=str(tmp_path / "vit"),
    )
    vit.train_epoch()
    vit.enable_mixed_precision()
    vit.scaler = SimpleNamespace(
        scale=lambda loss: loss,
        step=lambda _optimizer: None,
        update=lambda: None,
    )
    monkeypatch.setattr(torch, "autocast", lambda **_kwargs: nullcontext())
    vit.train_epoch()

    class QModel(Classifier):
        def forward(self, value):
            return super().forward(value)

    qmodel = QModel()
    qat = base_trainer.QATTrainer(
        qmodel,
        loader,
        loader,
        torch.optim.SGD(qmodel.parameters(), lr=0.1),
        checkpoint_dir=str(tmp_path / "qat"),
    )
    monkeypatch.setattr(qat, "_enable_qat", lambda: None)
    monkeypatch.setattr(qat, "_convert_to_quantized", lambda: None)
    monkeypatch.setattr(base_trainer.BaseModelTrainer, "train", lambda self, **_k: self.history)
    assert qat.train(qat_enabled=True)
    monkeypatch.setattr(torch.quantization, "prepare_qat", lambda model, **_k: model)
    monkeypatch.setattr(torch.ao.quantization, "get_default_qat_qconfig", lambda _engine: object())
    qat._enable_qat()
    monkeypatch.setattr(torch.quantization, "convert", lambda model, **_k: model)
    qat._convert_to_quantized()

    class Auxiliary(Classifier):
        def forward(self, value):
            logits = super().forward(value)
            return logits, logits * 0.5

    aux = base_trainer.HierCodeHiGITATrainer(
        Auxiliary(),
        loader,
        loader,
        torch.optim.SGD(Auxiliary().parameters(), lr=0.1),
        checkpoint_dir=str(tmp_path / "aux"),
    )
    assert aux.forward_pass(loader[0])[1].ndim == 0
    bad_aux = SimpleNamespace(
        to=lambda _device: bad_aux,
        parameters=list,
        __call__=lambda _x: ("bad", torch.ones(1)),
    )
    aux.model = bad_aux
    with pytest.raises(TypeError):
        aux.forward_pass(loader[0])

    for model_type in ("cnn", "rnn", "vit", "hiercode", "qat", "hiercode_higita"):
        created = base_trainer.setup_trainer_for_model(
            Classifier(),
            loader,
            loader,
            torch.optim.SGD(Classifier().parameters(), lr=0.1),
            model_type=model_type,
            checkpoint_dir=str(tmp_path / model_type),
        )
        assert created.model_type == model_type
    with pytest.raises(ValueError):
        base_trainer.setup_trainer_for_model(model, loader, loader, optimizer, model_type="bad")
