"""
Token-level POS Sequence Tagger using a PyTorch BiLSTM network.
Trained on silver-labeled token sequences constructed via Trie dictionary lookup.
"""

from __future__ import annotations

import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

# Define the global list of target POS tags
POS_TAGS = [
    "<PAD>",      # padding
    "unknown",    # Out of vocabulary / unrecognized
    "noun",       # Common Noun
    "proper_noun",# Proper Noun
    "noun_plural",# Plural Noun
    "adjective",  # Adjective
    "verb",       # Verb
    "adverb",     # Adverb / Particle
    "indeclinable",# Indeclinable
    "prefix",     # Prefix
    "suffix"      # Suffix / Postposition
]
TAG2ID = {tag: idx for idx, tag in enumerate(POS_TAGS)}
ID2TAG = {idx: tag for tag, idx in TAG2ID.items()}


class POSDataset(Dataset):
    """Dataset mapping sentences of words to POS tag ids."""

    def __init__(
        self,
        tokenized_sentences: list[list[str]],
        trie: Any,
        word_vocab: dict[str, int],
        max_len: int = 128
    ) -> None:
        self.examples = []
        for tokens in tokenized_sentences:
            if not tokens:
                continue
            # Truncate
            tokens = tokens[:max_len]
            # Construct word ids
            word_ids = [word_vocab.get(tok, word_vocab.get("<UNK>", 1)) for tok in tokens]
            
            # Construct POS tag ids via Trie lookup (silver labels)
            tag_ids = []
            for tok in tokens:
                entries = trie.search_exact(tok)
                tag_name = entries[0].pos_type if (entries and entries[0].pos_type in TAG2ID) else "unknown"
                tag_ids.append(TAG2ID[tag_name])
                
            self.examples.append({
                "word_ids": torch.tensor(word_ids, dtype=torch.long),
                "tag_ids": torch.tensor(tag_ids, dtype=torch.long),
                "length": len(word_ids)
            })

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        return self.examples[idx]


def collate_pos_batch(batch: list[dict]) -> dict:
    word_ids = pad_sequence(
        [b["word_ids"] for b in batch], batch_first=True, padding_value=0
    )
    tag_ids = pad_sequence(
        [b["tag_ids"] for b in batch], batch_first=True, padding_value=-1 # CrossEntropy ignores -1
    )
    lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
    return {
        "word_ids": word_ids,
        "tag_ids": tag_ids,
        "lengths": lengths
    }


class POSSequenceTagger(nn.Module):
    """BiLSTM POS sequence tagger."""

    def __init__(
        self,
        vocab_size: int,
        num_tags: int = len(POS_TAGS),
        embed_dim: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_tags)

    def forward(
        self,
        word_ids: torch.Tensor,
        tag_ids: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        embedded = self.dropout(self.embedding(word_ids))
        lstm_out, _ = self.lstm(embedded)
        logits = self.classifier(self.dropout(lstm_out))

        if tag_ids is not None:
            # Flatten for CrossEntropyLoss
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                tag_ids.view(-1),
                ignore_index=-1
            )
            return {"loss": loss, "logits": logits}

        return {"logits": logits}

    @torch.no_grad()
    def predict_pos(self, tokens: list[str], word_vocab: dict[str, int]) -> list[str]:
        """Predict POS tag for each token."""
        self.eval()
        device = next(self.parameters()).device
        word_ids = [word_vocab.get(tok, word_vocab.get("<UNK>", 1)) for tok in tokens]
        
        ids_t = torch.tensor([word_ids], dtype=torch.long, device=device)
        out = self.forward(ids_t)
        logits = out["logits"][0]
        preds = logits.argmax(dim=-1).cpu().tolist()
        return [ID2TAG[p] for p in preds]

    def save_checkpoint(self, path: Path | str, word_vocab: dict[str, int]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save model state
        payload = {
            "model_state": self.state_dict(),
            "word_vocab": word_vocab,
            "config": {
                "vocab_size": self.embedding.num_embeddings,
                "num_tags": self.classifier.out_features,
                "embed_dim": self.embedding.embedding_dim,
                "hidden_dim": self.lstm.hidden_size * 2,
                "num_layers": self.lstm.num_layers,
            }
        }
        torch.save(payload, str(path))

    @classmethod
    def load_checkpoint(cls, path: Path | str, device: torch.device | None = None) -> tuple[POSSequenceTagger, dict[str, int]]:
        device = device or torch.device("cpu")
        payload = torch.load(str(path), map_location=device, weights_only=False)
        cfg = payload["config"]
        model = cls(**cfg)
        model.load_state_dict(payload["model_state"])
        model.to(device)
        word_vocab = payload["word_vocab"]
        return model, word_vocab


def train_pos_model(
    tokenized_sentences: list[list[str]],
    trie: Any,
    output_path: Path | str,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str | None = None
) -> tuple[POSSequenceTagger, dict[str, int]]:
    """Train POS tagger and save model + vocabulary."""
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    
    # 1. Build word vocabulary
    word_counts = {}
    for sent in tokenized_sentences:
        for tok in sent:
            word_counts[tok] = word_counts.get(tok, 0) + 1
            
    word_vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in sorted(word_counts.items(), key=lambda x: x[1], reverse=True):
        if freq >= 1:
            word_vocab[word] = len(word_vocab)
            
    print(f"POS tagger word vocabulary size: {len(word_vocab):,}")

    # 2. Build datasets
    dataset = POSDataset(tokenized_sentences, trie, word_vocab)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_pos_batch
    )

    model = POSSequenceTagger(vocab_size=len(word_vocab)).to(device_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            word_ids = batch["word_ids"].to(device_t)
            tag_ids = batch["tag_ids"].to(device_t)
            
            optimizer.zero_grad()
            out = model(word_ids, tag_ids)
            loss = out["loss"]
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            steps += 1
        print(f"POS epoch {epoch}/{epochs}  loss={total_loss / max(steps, 1):.4f}")

    model.save_checkpoint(output_path, word_vocab)
    print(f"✓ POS Tagger checkpoint saved → {output_path}")
    return model, word_vocab
