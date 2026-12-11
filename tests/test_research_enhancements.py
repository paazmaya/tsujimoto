"""Focused tests for opt-in research components."""

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from scripts.compare_experiments import compare
from src.lib.config import ExperimentConfig
from src.lib.datasets import ResearchDataset
from src.lib.degradation import SealOverlay
from src.lib.experiment_runner import run_experiment
from src.lib.experiment_runtime import (
    ClassificationMetrics,
    ComponentLoss,
    EvaluationBatch,
    ModelOutput,
)
from src.lib.font_alignment import FontAlignmentClassifier, MMDLoss
from src.lib.granular_encoders import EntropyAwareStructuralEncoder
from src.lib.hierarchical_retrieval import (
    MarginGatedVerification,
    PrototypeBank,
    RadicalVerifier,
)
from src.lib.trajectory_processing import TrajectoryLRUClassifier, TrajectoryLRUEncoder


def test_prototype_bank_preserves_single_prototype_ranking():
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=torch.float32
    )
    labels = torch.tensor([0, 0, 1, 1])
    bank = PrototypeBank(2, 2, 1).fit(embeddings, labels)

    scores = bank.score(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))

    assert scores.argmax(dim=1).tolist() == [0, 1]


def test_prototype_bank_supports_multiple_sparse_style_modes():
    embeddings = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    labels = torch.tensor([0, 0, 1])
    bank = PrototypeBank(3, 2, 4).fit(embeddings, labels)

    assert bank.valid.sum().item() == 3
    assert not bank.valid[2].any().item()
    assert bank.prototypes.shape == (3, 4, 2)
    assert bank.score(torch.tensor([[1.0, 0.0]])).shape == (1, 3)


def test_seal_overlay_preserves_grayscale_and_rgb_channels():
    grayscale = torch.zeros(2, 1, 64, 64)
    rgb = torch.zeros(2, 3, 64, 64)

    torch.manual_seed(7)
    gray_result = SealOverlay()(grayscale, severity=0.8)
    torch.manual_seed(7)
    rgb_result = SealOverlay()(rgb, severity=0.8)

    assert gray_result.shape == grayscale.shape
    assert rgb_result.shape == rgb.shape
    assert 0.0 <= gray_result.min() <= gray_result.max() <= 1.0
    assert gray_result.abs().sum() > 0


def test_component_loss_and_classification_metrics_handle_auxiliary_terms():
    logits = torch.tensor([[3.0, 0.0], [0.0, 3.0], [2.0, 1.0]])
    labels = torch.tensor([0, 1, 1])
    output = ModelOutput(logits=logits, auxiliary_losses={"alignment": torch.tensor(0.5)})

    total, components = ComponentLoss()(output, labels, {"alignment": 0.2})
    metrics = ClassificationMetrics(2)
    metrics.update(logits, labels)

    assert total.item() > 0
    assert components["alignment"] == 0.5
    assert metrics.compute()["top_1_accuracy"] == 2 / 3
    assert len(metrics.per_class()["support"]) == 2


class _FeatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 3)
        self.classifier = nn.Linear(3, 2)

    def forward_features(self, images):
        return self.projection(images.flatten(1))

    def forward(self, images):
        return self.classifier(self.forward_features(images))


def test_mmd_is_zero_for_identical_features_and_wrapper_reports_auxiliary_loss():
    features = torch.randn(5, 4)
    loss = MMDLoss()(features, features)
    model = FontAlignmentClassifier(_FeatureModel(), loss_weight=0.25)
    batch = EvaluationBatch(
        images=features,
        labels=torch.tensor([0, 1, 0, 1, 0]),
        reference_images=features.clone(),
    )

    output = model(batch)

    assert loss == 0.0
    assert output.logits.shape == (5, 2)
    assert output.auxiliary_losses["font_mmd"] == 0.0


def test_margin_gated_verification_only_activates_for_close_candidates():
    verifier = MarginGatedVerification(RadicalVerifier(8, local_dim=4, embedding_dim=4), 0.1)
    global_scores = torch.tensor([[0.9, 0.1], [0.6, 0.55]])
    local_features = torch.randn(2, 3, 4)
    tokens = torch.ones(2, 2, 2, dtype=torch.long)
    masks = torch.ones_like(tokens, dtype=torch.bool)

    output = verifier(global_scores, local_features, tokens, masks)

    assert verifier.last_gate.tolist() == [False, True]
    assert output[0].tolist() == global_scores[0].tolist()


def test_entropy_structure_prior_ignores_padding_and_downweights_common_tokens():
    encoder = EntropyAwareStructuralEncoder(
        vocabulary_size=4,
        embedding_dim=3,
        token_frequencies=torch.tensor([1.0, 100.0, 2.0, 1.0]),
    )
    tokens = torch.tensor([[1, 2, 0], [1, 3, 2]])
    mask = tokens.ne(0)

    output = encoder(tokens, mask)

    assert output["embedding"].shape == (2, 3)
    assert output["token_prior"][0, 0] < output["token_prior"][0, 1]
    assert output["token_prior"][0, 2].item() == 0


def test_lru_trajectory_encoder_masks_padding_and_classifier_requires_trajectory():
    trajectories = torch.randn(3, 12, 3)
    lengths = torch.tensor([12, 7, 4])
    encoder = TrajectoryLRUEncoder(
        signature_window=4,
        hidden_dim=8,
        embedding_dim=6,
        num_layers=1,
    )
    classifier = TrajectoryLRUClassifier(num_classes=5, trajectory_embedding_dim=6)

    embedding = encoder(trajectories, lengths)
    output = classifier(
        EvaluationBatch(
            images=torch.randn(3, 1, 8, 8),
            labels=torch.tensor([0, 1, 2]),
            trajectories=trajectories,
            trajectory_lengths=lengths,
        )
    )

    assert embedding.shape == (3, 6)
    assert output.shape == (3, 5)


def test_path_signature_ignores_pen_up_segments():
    trajectories = torch.tensor(
        [
            [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [2.0, 2.0, 1.0]],
            [[0.0, 0.0, 1.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0]],
        ]
    )
    encoder = TrajectoryLRUEncoder(signature_window=3, hidden_dim=8, embedding_dim=6)

    signatures, valid = encoder.signature(trajectories, torch.tensor([3, 3]))

    assert signatures[0, 0, 1] > signatures[1, 0, 1]
    assert not valid[1, 0].item()


def test_experiment_runner_writes_comparable_summary(tmp_path):
    generator = torch.Generator().manual_seed(4)
    images = torch.randn(12, 32 * 32, generator=generator).numpy()
    labels = torch.arange(12).remainder(3).numpy()
    dataset = ResearchDataset(images, labels, image_size=32)
    train_loader = DataLoader(dataset, batch_size=3, shuffle=True)
    validation_loader = DataLoader(dataset, batch_size=3)
    config = ExperimentConfig(
        num_classes=3,
        image_size=32,
        epochs=1,
        batch_size=3,
        results_dir=str(tmp_path),
        experiment_name="prototype-seal-smoke",
        enabled_enhancements=("multi_prototypes", "seal_augmentation"),
        prototypes_per_class=2,
        prototype_sample_limit=4,
    )

    summary = run_experiment(
        config,
        train_loader,
        validation_loader,
        dataset_name="synthetic",
        device="cpu",
    )

    assert (Path(tmp_path) / "prototype-seal-smoke" / "summary.json").is_file()
    assert summary["final_validation_metrics"]["top_1_accuracy"] >= 0
    assert summary["prototype_validation_metrics"]["prototypes_per_class"] == 2


def test_experiment_comparator_rejects_different_splits():
    base = {
        "run_name": "base",
        "dataset": "x",
        "split_fingerprint": "one",
        "enhancements": [],
        "final_validation_metrics": {"top_1_accuracy": 0.5, "macro_recall": 0.4},
        "config": {"results_dir": "experiments"},
    }
    other = {
        **base,
        "run_name": "other",
        "split_fingerprint": "two",
    }

    try:
        compare([base, other])
    except ValueError:
        return
    raise AssertionError("Different split fingerprints must not be compared")
