"""Validated character-to-IDS/radical metadata."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor


class CharacterStructureProvider:
    """Load explicit Unicode IDS sequences and expose padded token tensors."""

    def __init__(self, source: str | Path) -> None:
        self.source = Path(source)
        if not self.source.is_file():
            raise FileNotFoundError(f"Character structure file not found: {self.source}")
        with self.source.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        entries = payload.get("characters", payload)
        if not isinstance(entries, Mapping):
            raise ValueError("Structure JSON must contain a 'characters' object")
        self.characters: dict[str, list[str]] = {}
        for character, tokens in entries.items():
            if (
                not isinstance(character, str)
                or not isinstance(tokens, Sequence)
                or isinstance(tokens, (str, bytes))
            ):
                raise ValueError(f"Invalid structure entry for {character!r}")
            normalized = [str(token) for token in tokens]
            if not normalized:
                raise ValueError(f"Structure entry for {character!r} cannot be empty")
            self.characters[character] = normalized
        class_mapping = payload.get("class_to_character", {})
        if not isinstance(class_mapping, Mapping):
            raise ValueError("'class_to_character' must be an object")
        self.class_to_character = {
            int(class_id): str(character) for class_id, character in class_mapping.items()
        }
        missing = set(self.class_to_character.values()) - self.characters.keys()
        if missing:
            raise ValueError(f"Missing structure entries for mapped characters: {sorted(missing)}")
        vocabulary = sorted({token for tokens in self.characters.values() for token in tokens})
        self.token_to_id = {
            "<pad>": 0,
            **{token: index + 1 for index, token in enumerate(vocabulary)},
        }
        self.id_to_token = {value: key for key, value in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(
        self, characters: Sequence[str], max_length: int | None = None
    ) -> tuple[Tensor, Tensor]:
        lengths = [len(self.characters[character]) for character in characters]
        sequence_length = max_length or max(lengths)
        tokens = torch.zeros(len(characters), sequence_length, dtype=torch.long)
        mask = torch.zeros_like(tokens, dtype=torch.bool)
        for row, character in enumerate(characters):
            sequence = self.characters[character][:sequence_length]
            for column, token in enumerate(sequence):
                tokens[row, column] = self.token_to_id[token]
                mask[row, column] = True
        return tokens, mask

    def token_frequencies(self) -> Tensor:
        frequencies = torch.zeros(self.vocab_size, dtype=torch.float64)
        for sequence in self.characters.values():
            for token in sequence:
                frequencies[self.token_to_id[token]] += 1
        frequencies[0] = 1
        return frequencies

    def encode_classes(
        self,
        class_ids: Tensor,
        max_length: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        characters = []
        for class_id in class_ids.flatten().tolist():
            try:
                characters.append(self.class_to_character[int(class_id)])
            except KeyError as error:
                raise KeyError(f"No character mapping for class {class_id}") from error
        tokens, mask = self.encode(characters, max_length)
        return tokens.reshape(*class_ids.shape, -1), mask.reshape(*class_ids.shape, -1)
