"""Production model architectures used by the training and conversion CLIs."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class LightweightKanjiNet(nn.Module):
    """Compact residual CNN for isolated-character classification."""

    def __init__(
        self,
        num_classes: int = 3036,
        input_channels: int = 1,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.image_size = image_size
        self.features = nn.Sequential(
            _ConvBlock(input_channels, 32),
            nn.MaxPool2d(2),
            _ConvBlock(32, 64),
            nn.MaxPool2d(2),
            _ConvBlock(64, 128),
            nn.MaxPool2d(2),
            _ConvBlock(128, 192),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(192, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def extract_features(self, x: Tensor) -> Tensor:
        return self.pool(self.features(x)).flatten(1)

    def forward_features(self, x: Tensor) -> Tensor:
        return F.relu(self.fc1(self.extract_features(x)))

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.forward_features(x))


class QuantizableLightweightKanjiNet(LightweightKanjiNet):
    """Lightweight CNN with quantization/dequantization stubs."""

    def __init__(
        self,
        num_classes: int = 3036,
        input_channels: int = 1,
        image_size: int = 64,
    ) -> None:
        super().__init__(num_classes, input_channels, image_size)
        self.quant = torch.ao.quantization.QuantStub()
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x: Tensor) -> Tensor:
        x = self.quant(x)
        x = super().forward(x)
        return self.dequant(x)


class KanjiRNN(nn.Module):
    """CNN feature extraction followed by a row-wise recurrent classifier."""

    def __init__(
        self,
        num_classes: int = 3036,
        hidden_size: int = 256,
        num_layers: int = 2,
        rnn_type: str = "lstm",
        input_channels: int = 1,
        image_size: int = 64,
        bidirectional: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.image_size = image_size
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        rnn_types = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}
        if rnn_type.lower() not in rnn_types:
            raise ValueError(f"Unknown RNN type: {rnn_type}")
        self.rnn_type = rnn_type.lower()
        self.rnn = rnn_types[self.rnn_type](
            input_size=64 * (image_size // 4),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        directions = 2 if bidirectional else 1
        self.classifier = nn.Linear(hidden_size * directions, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        features = self.cnn(x)
        batch, channels, height, width = features.shape
        sequence = features.flatten(2).transpose(1, 2).reshape(batch, height, channels * width)
        output, _ = self.rnn(sequence)
        return self.classifier(output[:, -1])


class HierCodeNet(nn.Module):
    """CNN classifier with differentiable hierarchical codebook projections."""

    def __init__(
        self,
        num_classes: int = 3036,
        codebook_size: int = 128,
        num_levels: int = 4,
        input_channels: int = 1,
        image_size: int = 64,
        feature_dim: int = 256,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
        self.encoder = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            _ConvBlock(32, 64),
            nn.MaxPool2d(2),
            _ConvBlock(64, 128),
            nn.AdaptiveAvgPool2d(1),
        )
        self.feature_projection = nn.Linear(128, feature_dim)
        self.codebooks = nn.ModuleList(
            [nn.Embedding(codebook_size, feature_dim) for _ in range(num_levels)]
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward_features(self, x: Tensor) -> Tensor:
        features = self.encoder(self.conv1(x)).flatten(1)
        features = F.relu(self.feature_projection(features))
        quantized = features
        for module in self.codebooks:
            if not isinstance(module, nn.Embedding):
                raise TypeError("HierCode codebooks must be embedding modules")
            codebook = module
            weights = codebook.weight
            distances = (features.unsqueeze(1) - weights.unsqueeze(0)).square().sum(dim=-1)
            selected = weights[distances.argmin(dim=1)]
            quantized = quantized + selected
        return quantized / (len(self.codebooks) + 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.forward_features(x))


class HierCodeHiGITA(HierCodeNet):
    """HierCode backbone with a multi-granular projection head."""

    def __init__(
        self,
        num_classes: int = 3036,
        codebook_size: int = 128,
        num_levels: int = 4,
        input_channels: int = 1,
        image_size: int = 64,
        feature_dim: int = 256,
    ) -> None:
        super().__init__(
            num_classes,
            codebook_size,
            num_levels,
            input_channels,
            image_size,
            feature_dim,
        )
        self.stroke_projection = nn.Linear(feature_dim, feature_dim)
        self.radical_projection = nn.Linear(feature_dim, feature_dim)
        self.character_projection = nn.Linear(feature_dim, feature_dim)

    def forward_features(self, x: Tensor) -> Tensor:
        features = super().forward_features(x)
        stroke = F.gelu(self.stroke_projection(features))
        radical = F.gelu(self.radical_projection(stroke))
        return F.layer_norm(
            self.character_projection(radical),
            self.character_projection(radical).shape[-1:],
        )


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        attended, _ = self.attention(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attended
        return x + self.mlp(self.norm2(x))


class KanjiViT(nn.Module):
    """Small Vision Transformer for fixed-size character images."""

    def __init__(
        self,
        num_classes: int = 3036,
        image_size: int = 64,
        patch_size: int = 8,
        dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        mlp_dim: int = 768,
        input_channels: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        num_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(
            input_channels, dim, kernel_size=patch_size, stride=patch_size
        )
        self.class_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [_TransformerBlock(dim, num_heads, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.class_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=math.sqrt(1 / max(num_patches, 1)))

    def forward_features(self, x: Tensor) -> Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        class_tokens = self.class_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat((class_tokens, tokens), dim=1)
        tokens = self.dropout(tokens + self.position_embedding[:, : tokens.shape[1]])
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)[:, 0]

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.forward_features(x))

