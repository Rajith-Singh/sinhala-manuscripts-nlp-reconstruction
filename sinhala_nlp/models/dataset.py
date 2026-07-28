"""PyTorch datasets for character-level Sinhala models."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from sinhala_nlp.config import BMES_TAG2ID, SEG_MAX_LEN
from sinhala_nlp.models.char_vocab import CharVocabulary, MASK_TOKEN


class SegmentationDataset(Dataset):
    """JSONL dataset of unspaced streams with BMES labels."""

    def __init__(
        self,
        jsonl_path: Path,
        vocab: CharVocabulary,
        max_len: int = SEG_MAX_LEN,
    ) -> None:
        self.vocab = vocab
        self.max_len = max_len
        self.examples: list[dict] = []

        with open(jsonl_path, "r", encoding="utf-8") as handle:
            for line in handle:
                self.examples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        ex = self.examples[idx]
        text = ex["unspaced"][: self.max_len]
        tags = ex["bmes_tags"][: len(text)]

        char_ids = torch.tensor(self.vocab.encode(text), dtype=torch.long)
        tag_ids = torch.tensor([BMES_TAG2ID[t] for t in tags], dtype=torch.long)

        return {
            "char_ids": char_ids,
            "tag_ids": tag_ids,
            "text": text,
            "gold_tokens": ex["gold_tokens"],
        }


def collate_segmentation_batch(batch: list[dict]) -> dict:
    """Pad variable-length character sequences."""
    char_ids = pad_sequence(
        [b["char_ids"] for b in batch],
        batch_first=True,
        padding_value=0,
    )
    tag_ids = pad_sequence(
        [b["tag_ids"] for b in batch],
        batch_first=True,
        padding_value=0,
    )
    lengths = torch.tensor([len(b["char_ids"]) for b in batch], dtype=torch.long)
    return {
        "char_ids": char_ids,
        "tag_ids": tag_ids,
        "lengths": lengths,
        "texts": [b["text"] for b in batch],
        "gold_tokens": [b["gold_tokens"] for b in batch],
    }


class CharLMDataset(Dataset):
    """
    Character language modeling with optional masked infilling positions.

    Each sample is a contiguous unspaced Sinhala string; training uses
    next-character prediction and random character masking (Task 2).
    """

    def __init__(
        self,
        jsonl_path: Path,
        vocab: CharVocabulary,
        max_len: int = SEG_MAX_LEN,
        mask_prob: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.vocab = vocab
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.rng = random.Random(seed)
        self.texts: list[str] = []

        with open(jsonl_path, "r", encoding="utf-8") as handle:
            for line in handle:
                ex = json.loads(line)
                text = ex["unspaced"][: max_len - 2]
                if len(text) >= 2:
                    self.texts.append(text)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        text = self.texts[idx]
        ids = self.vocab.encode(text)

        input_ids = ids[:-1]
        target_ids = ids[1:]

        masked_input = list(input_ids)
        mask_positions = torch.zeros(len(input_ids), dtype=torch.bool)
        for i in range(len(masked_input)):
            if self.rng.random() < self.mask_prob:
                masked_input[i] = self.vocab.mask_id
                mask_positions[i] = True

        return {
            "input_ids": torch.tensor(masked_input, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "mask_positions": mask_positions,
        }


def collate_char_lm_batch(batch: list[dict]) -> dict:
    input_ids = pad_sequence(
        [b["input_ids"] for b in batch], batch_first=True, padding_value=0
    )
    target_ids = pad_sequence(
        [b["target_ids"] for b in batch], batch_first=True, padding_value=0
    )
    mask_positions = pad_sequence(
        [b["mask_positions"] for b in batch], batch_first=True, padding_value=False
    )
    lengths = torch.tensor([len(b["input_ids"]) for b in batch], dtype=torch.long)
    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "mask_positions": mask_positions,
        "lengths": lengths,
    }
