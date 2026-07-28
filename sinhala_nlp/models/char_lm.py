"""
Character-level language model for next-character and infill prediction.

Supports:
  - Autoregressive next-character generation
  - Masked character infilling (corrupted sequence completion)
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sinhala_nlp.config import CHAR_LM_EMBED_DIM, CHAR_LM_HIDDEN_DIM, CHAR_LM_NUM_LAYERS
from sinhala_nlp.models.char_vocab import CharVocabulary


class CharLanguageModel(nn.Module):
    """BiLSTM character LM with optional masked-position loss weighting."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = CHAR_LM_EMBED_DIM,
        hidden_dim: int = CHAR_LM_HIDDEN_DIM,
        num_layers: int = CHAR_LM_NUM_LAYERS,
        dropout: float = 0.2,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        mask_positions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        embedded = self.dropout(self.embedding(input_ids))
        seq_lengths = lengths if lengths is not None else input_ids.ne(self.pad_id).sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            seq_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        lstm_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        logits = self.output(self.dropout(lstm_out))

        if target_ids is None:
            return {"logits": logits}

        loss = F.cross_entropy(
            logits.view(-1, self.vocab_size),
            target_ids.reshape(-1),
            ignore_index=self.pad_id,
            reduction="none",
        ).view_as(target_ids)

        valid = target_ids.ne(self.pad_id).float()
        if mask_positions is not None:
            # Up-weight masked positions for infill training
            weights = torch.where(mask_positions, 2.0, 1.0)
            loss = loss * weights

        loss = (loss * valid).sum() / valid.sum().clamp(min=1.0)
        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def predict_next_char(
        self,
        prefix: str,
        vocab: CharVocabulary,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Return top-k next character candidates for *prefix*."""
        self.eval()
        device = next(self.parameters()).device
        ids = torch.tensor([vocab.encode(prefix)], dtype=torch.long, device=device)
        out = self.forward(ids)
        logits = out["logits"][0, -1]
        probs = F.softmax(logits, dim=-1)
        top_probs, top_ids = probs.topk(top_k)
        return [
            (vocab.id2token.get(int(i.item()), "?"), float(p.item()))
            for p, i in zip(top_probs, top_ids)
            if int(i.item()) not in (vocab.pad_id, vocab.sos_id, vocab.eos_id)
        ]

    @torch.no_grad()
    def infill_missing(
        self,
        text_with_masks: str,
        vocab: CharVocabulary,
        mask_char: str = "▁",
    ) -> str:
        """
        Fill positions marked with *mask_char* using argmax predictions.

        Example: ``"ම▁▁ය"`` → model fills masked slots left-to-right.
        """
        self.eval()
        device = next(self.parameters()).device
        chars = list(text_with_masks)
        filled: list[str] = []

        for i, ch in enumerate(chars):
            if ch != mask_char:
                filled.append(ch)
                continue

            prefix = "".join(filled)
            context_ids = vocab.encode(prefix + mask_char)
            if not context_ids:
                filled.append("")
                continue

            ids = torch.tensor([context_ids], dtype=torch.long, device=device)
            out = self.forward(ids)
            pred_id = int(out["logits"][0, -1].argmax().item())
            pred_char = vocab.id2token.get(pred_id, "")
            filled.append(pred_char if pred_char not in vocab.token2id or pred_id > 4 else "")

        return "".join(filled)

    @torch.no_grad()
    def generate(
        self,
        prefix: str,
        vocab: CharVocabulary,
        max_chars: int = 20,
        stop_chars: set[str] | None = None,
    ) -> str:
        """Autoregressively extend *prefix* by up to *max_chars*."""
        self.eval()
        device = next(self.parameters()).device
        stop_chars = stop_chars or set()
        generated = prefix

        for _ in range(max_chars):
            ids = torch.tensor([vocab.encode(generated)], dtype=torch.long, device=device)
            out = self.forward(ids)
            next_id = int(out["logits"][0, -1].argmax().item())
            next_ch = vocab.id2token.get(next_id, "")
            if next_id in (vocab.pad_id, vocab.eos_id) or not next_ch:
                break
            if next_ch in stop_chars:
                break
            generated += next_ch

        return generated

    def save_checkpoint(self, path: Path, vocab: CharVocabulary, **meta) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        vocab.save(path.parent / "char_vocab.json")
        torch.save(
            {
                "model_state": self.state_dict(),
                "vocab_path": str(path.parent / "char_vocab.json"),
                "config": {
                    "vocab_size": len(vocab),
                    "embed_dim": CHAR_LM_EMBED_DIM,
                    "hidden_dim": CHAR_LM_HIDDEN_DIM,
                    "num_layers": CHAR_LM_NUM_LAYERS,
                    "pad_id": self.pad_id,
                },
                "meta": meta,
            },
            path,
        )

    @classmethod
    def load_checkpoint(
        cls,
        path: Path,
        device: torch.device | None = None,
    ) -> tuple["CharLanguageModel", CharVocabulary]:
        device = device or torch.device("cpu")
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["config"])
        model.load_state_dict(payload["model_state"])
        model.to(device)
        vocab = CharVocabulary.load(Path(payload["vocab_path"]))
        return model, vocab
