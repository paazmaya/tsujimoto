from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.lib import (
    degradation,
)
from src.lib import (
    experiment_components as components,
)
from src.lib import (
    hierarchical_retrieval as retrieval,
)
from src.lib import (
    trajectory_processing as trajectory,
)
from src.lib.character_structure import CharacterStructureProvider
from src.lib.experiment_runtime import EvaluationBatch


class TinyModel(nn.Module):
    def __init__(self, classes=3):
        super().__init__()
        self.classifier = nn.Linear(4, classes)

    def forward_features(self, image):
        return image.flatten(1)[:, :4]

    def forward(self, image):
        return self.classifier(self.forward_features(image))


def test_experiment_components_all_optional_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with pytest.raises(TypeError):
        components._feature_projection(nn.Identity(), torch.ones(1, 4))
    dataset = components.EnhancedDataset([(torch.ones(1), 1), {"image": torch.ones(1), "label": 1}])
    assert len(dataset) == 2 and dataset[0]["labels"] == 1
    with pytest.raises(TypeError):
        components.EnhancedDataset([object()])[0]

    source = tmp_path / "structure.json"
    source.write_text(
        '{"characters":{"A":["x"],"B":["x"],"C":["x"]},"class_to_character":{"0":"A","1":"B","2":"C"}}'
    )
    structure = CharacterStructureProvider(source)

    class Renderer:
        def render(self, class_id):
            return torch.tensor([class_id], dtype=torch.float32)

    enhanced = components.EnhancedDataset(
        [(torch.ones(1), 1)], Renderer(), structure, max_structure_length=1
    )
    sample = enhanced[0]
    assert sample["reference_images"].numel() == 1 and sample["structure_mask"].any()

    model = TinyModel()
    batch = EvaluationBatch(
        torch.ones(2, 1, 2, 2),
        torch.tensor([0, 1]),
        structure_tokens=torch.ones(2, 1, dtype=torch.long),
        structure_mask=torch.ones(2, 1, dtype=torch.bool),
    )
    pipeline = degradation.create_degradation_pipeline(["noise"], probability=1.0)
    degradation_classifier = components.DegradationClassifier(model, pipeline)
    degradation_classifier.train()
    assert degradation_classifier(batch).diagnostics
    degradation_classifier.eval()
    assert degradation_classifier(batch).logits.shape == (2, 3)

    structure_classifier = components.StructureEnhancedClassifier(
        model,
        structure,
        3,
        enable_entropy=True,
        enable_radical_verification=True,
        top_k=2,
        margin_threshold=100,
    )
    structure_classifier.eval()
    output = structure_classifier(batch)
    assert output.embeddings is not None and output.diagnostics
    with pytest.raises(ValueError):
        structure_classifier(
            EvaluationBatch(batch.images, batch.labels, structure_tokens=None, structure_mask=None)
        )
    with pytest.raises(TypeError):
        components.StructureEnhancedClassifier(nn.Identity(), structure, 3)

    class FC2Model(TinyModel):
        def __init__(self):
            super().__init__()
            self.fc2 = nn.Linear(4, 3)
            del self.classifier

    assert components.StructureEnhancedClassifier._infer_feature_dim(FC2Model()) == 4

    composite = components.CompositeResearchClassifier(
        model,
        3,
        degradation=pipeline,
        font_alignment_weight=1,
        structure=structure,
        entropy_structure=True,
        radical_verification=True,
    )
    composite.train()
    with pytest.raises(ValueError):
        composite(batch)
    aligned = EvaluationBatch(
        **{
            **batch.__dict__,
            "reference_images": torch.ones_like(batch.images),
        }
    )
    assert "font_mmd" in composite(aligned).auxiliary_losses
    plain = components.CompositeResearchClassifier(model, 3)
    assert plain(batch).embeddings is not None
    with pytest.raises(TypeError):
        components.CompositeResearchClassifier(nn.Identity(), 3, font_alignment_weight=1)
    assert components.build_degradation_pipeline(["blur"])


def test_degradation_all_paths(monkeypatch: pytest.MonkeyPatch):
    image = torch.rand(1, 3, 16, 16)
    config = degradation.DegradationConfig(
        degradation_types=list(degradation.DegradationType),
        degradation_enabled=True,
        probability=1,
    )
    pipeline = degradation.DegradationPipeline(config)
    config.degradation_enabled = False
    assert pipeline(image).shape == image.shape
    config.degradation_enabled = True
    assert pipeline(image).shape == image.shape
    assert pipeline(image[0], severity=0.2, degradation_type="noise").shape == (3, 16, 16)
    assert pipeline(image, degradation_type="missing").shape == image.shape

    monkeypatch.setattr(degradation, "KORNIA_AVAILABLE", False)
    blur = degradation.GaussianBlur()
    assert blur(torch.rand(1, 1, 16, 16), 0.5).shape == (1, 1, 16, 16)
    assert blur(image, 0.5).shape == image.shape
    assert degradation.StainDegradation()(image, 0.4).shape == image.shape
    assert degradation.ContrastShift()(image, 0.4).shape == image.shape
    for channels in (1, 3, 4):
        assert degradation.SealOverlay()(torch.rand(1, channels, 20, 20), 0.8).shape[1] == channels
    with pytest.raises(ValueError):
        degradation.SealOverlay(0)
    assert degradation.WarpingDistortion()(image, 0.0).shape == image.shape
    assert degradation.WarpingDistortion()(image, 0.5).shape == image.shape
    assert degradation.BinarizationNoise()(image, 0.5).shape == image.shape
    assert degradation.AdditiveNoise()(image, 0.5).shape == image.shape

    monkeypatch.setattr(degradation, "KORNIA_AVAILABLE", True)
    degradation.K = SimpleNamespace(
        filters=SimpleNamespace(gaussian_blur2d=lambda value, *_a, **_k: value),
        geometry=SimpleNamespace(
            transform=SimpleNamespace(
                get_perspective_transform=lambda *_a, **_k: torch.eye(3).unsqueeze(0),
                warp_perspective=lambda value, *_a, **_k: value,
            )
        ),
    )
    assert blur(image).shape == image.shape
    assert degradation.WarpingDistortion()(image).shape == image.shape
    assert degradation.create_degradation_pipeline(None)


def test_trajectory_processing_all_modules_and_errors():
    config = trajectory.TrajectoryConfig()
    coordinates = torch.tensor([[0.0, 0.0, 0.2, 0.0], [1.0, 2.0, 0.8, 1.0], [2.0, 1.0, 1.0, 2.0]])
    normalized = trajectory.TrajectoryNormalizer(config)(coordinates)
    assert normalized.shape == (3, 5)
    config.normalize_scale = False
    config.normalize_speed = False
    assert trajectory.TrajectoryNormalizer(config)(coordinates[:, :2]).shape == (3, 3)
    augmentation = trajectory.TrajectoryAugmentation(config)
    assert augmentation(coordinates, training=False) is coordinates
    config.rotation_range = config.scale_range = config.jitter_std = 0
    assert torch.equal(augmentation(coordinates), coordinates)
    config.rotation_range = config.scale_range = config.jitter_std = 0.1
    assert augmentation(coordinates).shape == coordinates.shape
    assert trajectory.TrajectoryAugmentation._rotate(coordinates, 0.1).shape == coordinates.shape

    extractor = trajectory.StrokeExtractor()
    strokes, stroke_ids = extractor(coordinates)
    assert strokes and stroke_ids.shape == (3,)
    explicit = torch.tensor([1, 0, 1])
    assert extractor(coordinates, explicit)[0]

    encoder = trajectory.StrokeRNNEncoder(4, 8, 8, 1, 0)
    empty = encoder([])
    assert empty[0].shape == (1, 8)
    embeddings, pooled = encoder([coordinates, coordinates], max_strokes=1, max_points_per_stroke=2)
    assert embeddings.shape == (1, 8) and pooled.shape == (8,)

    signature = trajectory.SlidingWindowPathSignature(2)
    features, valid = signature(
        torch.arange(24, dtype=torch.float32).view(2, 4, 3),
        torch.tensor([4, 2]),
    )
    assert features.shape[:2] == valid.shape == (2, 3)
    with pytest.raises(ValueError):
        trajectory.SlidingWindowPathSignature(1)
    with pytest.raises(ValueError):
        signature(torch.ones(2, 3), torch.ones(2))

    recurrent = trajectory.LinearRecurrentUnit(2, 4, 3, 2)
    output, pooled = recurrent(
        torch.ones(2, 3, 2),
        torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool),
    )
    assert output.shape == (2, 3, 3) and pooled.shape == (2, 3)
    with pytest.raises(ValueError):
        recurrent(torch.ones(2, 3), torch.ones(2, 3))
    lru = trajectory.TrajectoryLRUEncoder(signature_window=2, hidden_dim=4, embedding_dim=3)
    assert lru(torch.ones(2, 4, 3), torch.tensor([4, 2])).shape == (2, 3)
    batch = EvaluationBatch(
        images=torch.ones(2, 1, 2, 2),
        labels=torch.tensor([0, 1]),
        trajectories=torch.ones(2, 4, 3),
        trajectory_lengths=torch.tensor([4, 2]),
    )
    classifier = trajectory.TrajectoryLRUClassifier(3, 3, image_feature_dim=4)
    assert classifier(batch).shape == (2, 3)
    with pytest.raises(ValueError):
        classifier(EvaluationBatch(batch.images, batch.labels))
    hybrid_backbone = TinyModel()
    classifier = trajectory.TrajectoryLRUClassifier(
        3, 3, image_backbone=hybrid_backbone, image_feature_dim=4
    )
    assert classifier(batch).shape == (2, 3)

    attention = trajectory.StrokeAttentionModule(8)
    assert attention(torch.ones(3, 8)).shape == (8,)
    assert attention(torch.ones(2, 3, 8)).shape == (2, 8)


def test_hierarchical_retrieval_all_paths():
    bank = retrieval.PrototypeBank(3, 4, 2)
    embeddings = torch.tensor([[1.0, 0, 0, 0], [0.9, 0.1, 0, 0], [0, 1, 0, 0], [0, 0.9, 0.1, 0]])
    labels = torch.tensor([0, 0, 1, 1])
    assert bank.fit(embeddings, labels).score(embeddings).shape == (4, 3)
    assert len(bank.flattened_candidates()[0]) == 4
    with pytest.raises(ValueError):
        bank.fit(torch.ones(2, 3), torch.ones(2))
    with pytest.raises(ValueError):
        bank.fit(torch.ones(2, 4), torch.ones(3))
    with pytest.raises(ValueError):
        retrieval.PrototypeBank(1, 2, 0)
    assert retrieval._deterministic_kmeans(embeddings, 1, 2).shape == (1, 4)
    assert retrieval._deterministic_kmeans(embeddings, 3, 2).shape == (3, 4)

    global_encoder = retrieval.GlobalBranchEncoder(4, 8, 10)
    image, ids = global_encoder(torch.ones(2, 4), torch.tensor([[1, 2], [2, 3]]))
    assert image.shape == ids.shape == (2, 8)
    assert torch.equal(global_encoder(torch.ones(2, 4))[1], torch.zeros(2, 8))
    local = retrieval.LocalBranchEncoder(4, 3, 8, 2)
    patches = torch.ones(2, 3, 4)
    assert local(patches).shape == (2, 3, 8)
    assert local(patches, torch.ones(2, 3, 8)).shape == (2, 3, 8)
    mask = retrieval.StructureFilteringMask(8, 10)
    assert mask(torch.tensor([[1, 2]]), torch.ones(1, 2, 8)).shape == (1, 2)
    retriever = retrieval.CoarseToFineRetriever(global_encoder, local, mask, 2, 8)
    candidates = torch.randn(4, 8)
    with pytest.raises(ValueError):
        retriever(torch.ones(2, 4))
    assert retriever(torch.ones(2, 4), candidate_embeddings=candidates)[0].shape == (2, 2)
    assert retriever(
        torch.ones(2, 4),
        torch.tensor([[1, 2], [2, 3]]),
        torch.randn(4, 1, 8),
    )[0].shape == (2, 2)
    with pytest.raises(ValueError):
        retriever(torch.ones(2, 4), candidate_embeddings=torch.ones(4))

    scores = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    for strategy in ("multiplicative", "additive", "attention"):
        assert retrieval.MultiplicativeFusion(strategy)(scores, scores).shape == scores.shape
    with pytest.raises(ValueError):
        retrieval.MultiplicativeFusion("bad")(scores, scores)
    verifier = retrieval.RadicalVerifier(10, 4, 8)
    with pytest.raises(ValueError):
        verifier(torch.ones(2, 4), torch.ones(2, 3), torch.ones(2, 3))
    candidate_tokens = torch.tensor([[[1, 2]], [[2, 0]]])
    candidate_masks = torch.tensor([[[1, 1]], [[1, 0]]], dtype=torch.bool)
    assert verifier(torch.ones(2, 3, 4), candidate_tokens, candidate_masks).shape == (2, 1)
    gate = retrieval.MarginGatedVerification(verifier, 100)
    assert (
        gate(scores, torch.ones(2, 1, 4), candidate_tokens, candidate_masks).shape == scores.shape
    )
    assert gate(torch.ones(2, 1), torch.ones(2, 1, 4), candidate_tokens, candidate_masks).shape == (
        2,
        1,
    )
    assert retrieval.create_glhpn_retriever(4, 8, 4, 3, 2)
