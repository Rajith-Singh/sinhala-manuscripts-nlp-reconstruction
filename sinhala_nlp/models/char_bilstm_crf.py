"""Character-level BiLSTM-CRF sequence tagger for BMES segmentation."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from sinhala_nlp.config import (
    BMES_ID2TAG,
    BMES_TAGS,
    SEG_DROPOUT,
    SEG_EMBED_DIM,
    SEG_HIDDEN_DIM,
    SEG_NUM_LAYERS,
)
from sinhala_nlp.models.char_vocab import CharVocabulary
from sinhala_nlp.models.crf import LinearChainCRF
from sinhala_nlp.preprocessing.synthetic_data import bmes_to_tokens


class CharBiLSTMCRF(nn.Module):
    """
    Character embedding → BiLSTM → linear emissions → CRF.

    Predicts BMES boundary tags for unspaced Sinhala strings.
    """

    def __init__(
        self,
        vocab_size: int,
        num_tags: int = len(BMES_TAGS),
        embed_dim: int = SEG_EMBED_DIM,
        hidden_dim: int = SEG_HIDDEN_DIM,
        num_layers: int = SEG_NUM_LAYERS,
        dropout: float = SEG_DROPOUT,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.num_tags = num_tags

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_tags)
        self.crf = LinearChainCRF(num_tags, batch_first=True)

    def forward(
        self,
        char_ids: torch.Tensor,
        tag_ids: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | list[list[int]]]:
        mask = char_ids.ne(self.pad_id)
        emissions = self._emit(char_ids, mask)

        if tag_ids is not None:
            loss = self.crf(emissions, tag_ids, mask)
            return {"loss": loss, "emissions": emissions}

        best_paths = self.crf.decode(emissions, mask)
        return {"tags": best_paths, "emissions": emissions}

    def _emit(self, char_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(char_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            mask.sum(1).cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        lstm_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        lstm_out = self.dropout(lstm_out)
        return self.classifier(lstm_out)

    @torch.no_grad()
    def predict_tags(self, text: str, vocab: CharVocabulary) -> list[str]:
        """Predict BMES tags for a single unspaced string."""
        self.eval()
        device = next(self.parameters()).device
        ids = torch.tensor([vocab.encode(text)], dtype=torch.long, device=device)
        lengths = torch.tensor([len(text)], dtype=torch.long, device=device)
        out = self.forward(ids, lengths=lengths)
        tag_ids = out["tags"][0]
        return [BMES_ID2TAG[i] for i in tag_ids[: len(text)]]

    def predict_tokens(self, text: str, vocab: CharVocabulary) -> list[str]:
        tags = self.predict_tags(text, vocab)
        return bmes_to_tokens(text, tags)

    def save_checkpoint(self, path: Path, vocab: CharVocabulary, **meta) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state": self.state_dict(),
            "vocab_path": str(path.parent / "char_vocab.json"),
            "config": {
                "vocab_size": len(vocab),
                "num_tags": self.num_tags,
                "embed_dim": SEG_EMBED_DIM,
                "hidden_dim": SEG_HIDDEN_DIM,
                "num_layers": SEG_NUM_LAYERS,
                "dropout": SEG_DROPOUT,
                "pad_id": self.pad_id,
            },
            "meta": meta,
        }
        vocab.save(path.parent / "char_vocab.json")
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        device: torch.device | None = None,
    ) -> tuple["CharBiLSTMCRF", CharVocabulary]:
        device = device or torch.device("cpu")
        payload = torch.load(path, map_location=device, weights_only=False)
        cfg = payload["config"]
        model = cls(**cfg)
        model.load_state_dict(payload["model_state"])
        model.to(device)
        vocab = CharVocabulary.load(Path(payload["vocab_path"]))
        return model, vocab
