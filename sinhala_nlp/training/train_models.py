"""Training utilities for Module 2 models."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sinhala_nlp.config import (
    BMES_ID2TAG,
    CHAR_LM_DIR,
    SEGMENTER_DIR,
    SYNTHETIC_DATA_DIR,
)
from sinhala_nlp.evaluation.metrics import compute_segmentation_metrics
from sinhala_nlp.models.char_bilstm_crf import CharBiLSTMCRF
from sinhala_nlp.models.char_lm import CharLanguageModel
from sinhala_nlp.models.char_vocab import CharVocabulary
from sinhala_nlp.models.dataset import (
    CharLMDataset,
    SegmentationDataset,
    collate_char_lm_batch,
    collate_segmentation_batch,
)
from sinhala_nlp.preprocessing.synthetic_data import bmes_to_tokens


def build_vocab_from_jsonl(paths: list[Path]) -> CharVocabulary:
    texts: list[str] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                ex = json.loads(line)
                texts.append(ex["unspaced"])
    vocab = CharVocabulary()
    vocab.build_from_texts(texts)
    return vocab


def train_segmenter(
    *,
    train_path: Path = SYNTHETIC_DATA_DIR / "train.jsonl",
    val_path: Path = SYNTHETIC_DATA_DIR / "val.jsonl",
    output_dir: Path = SEGMENTER_DIR,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str | None = None,
) -> dict:
    """Train CharBiLSTM-CRF and save checkpoint + validation metrics."""
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = build_vocab_from_jsonl([train_path, val_path])
    train_ds = SegmentationDataset(train_path, vocab)
    val_ds = SegmentationDataset(val_path, vocab)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_segmentation_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_segmentation_batch,
    )

    model = CharBiLSTMCRF(vocab_size=len(vocab), pad_id=vocab.pad_id).to(device_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in train_loader:
            char_ids = batch["char_ids"].to(device_t)
            tag_ids = batch["tag_ids"].to(device_t)
            optimizer.zero_grad()
            out = model(char_ids, tag_ids)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

        val_metrics = evaluate_segmenter(model, val_loader, vocab, device_t)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / max(steps, 1),
            **val_metrics,
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{epochs}  loss={record['train_loss']:.4f}  "
            f"tag_f1={val_metrics.get('tag_micro_f1', 0):.4f}  "
            f"token_f1={val_metrics.get('f1', 0):.4f}"
        )

    ckpt_path = output_dir / "segmenter.pt"
    model.save_checkpoint(ckpt_path, vocab, history=history)
    with open(output_dir / "train_history.json", "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    return {"checkpoint": str(ckpt_path), "history": history}


@torch.no_grad()
def evaluate_segmenter(
    model: CharBiLSTMCRF,
    loader: DataLoader,
    vocab: CharVocabulary,
    device: torch.device,
) -> dict:
    model.eval()
    all_tag_p: list[str] = []
    all_tag_g: list[str] = []
    token_metrics: list[dict] = []

    for batch in loader:
        char_ids = batch["char_ids"].to(device)
        mask = char_ids.ne(vocab.pad_id)
        out = model(char_ids)
        pred_paths = out["tags"]

        for i, text in enumerate(batch["texts"]):
            pred_tags = [BMES_ID2TAG[t] for t in pred_paths[i][: len(text)]]
            gold_tags = [BMES_ID2TAG[int(t)] for t in batch["tag_ids"][i][: len(text)]]
            all_tag_p.extend(pred_tags)
            all_tag_g.extend(gold_tags)

            pred_tokens = bmes_to_tokens(text, pred_tags)
            gold_tokens = batch["gold_tokens"][i]
            token_metrics.append(
                compute_segmentation_metrics(pred_tokens, gold_tokens)
            )

    from sinhala_nlp.evaluation.metrics import tag_f1

    metrics = tag_f1(all_tag_p, all_tag_g)
    if token_metrics:
        for key in ("precision", "recall", "f1"):
            metrics[key] = sum(m[key] for m in token_metrics) / len(token_metrics)
    return metrics


def train_char_lm(
    *,
    train_path: Path = SYNTHETIC_DATA_DIR / "train.jsonl",
    val_path: Path = SYNTHETIC_DATA_DIR / "val.jsonl",
    output_dir: Path = CHAR_LM_DIR,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str | None = None,
) -> dict:
    """Train character language model for next-char / infill prediction."""
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = build_vocab_from_jsonl([train_path, val_path])
    train_ds = CharLMDataset(train_path, vocab)
    val_ds = CharLMDataset(val_path, vocab, seed=99)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_char_lm_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_char_lm_batch,
    )

    model = CharLanguageModel(vocab_size=len(vocab), pad_id=vocab.pad_id).to(device_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: list[dict] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device_t)
            target_ids = batch["target_ids"].to(device_t)
            mask_pos = batch["mask_positions"].to(device_t)
            lengths = batch["lengths"]

            optimizer.zero_grad()
            out = model(input_ids, target_ids, lengths, mask_pos)
            loss = out["loss"]
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

        val_loss = _eval_char_lm_loss(model, val_loader, device_t)
        record = {"epoch": epoch, "train_loss": total_loss / max(steps, 1), "val_loss": val_loss}
        history.append(record)
        print(f"CharLM epoch {epoch}/{epochs}  train={record['train_loss']:.4f}  val={val_loss:.4f}")

    ckpt = output_dir / "char_lm.pt"
    model.save_checkpoint(ckpt, vocab, history=history)
    with open(output_dir / "train_history.json", "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    return {"checkpoint": str(ckpt), "history": history}


@torch.no_grad()
def _eval_char_lm_loss(model: CharLanguageModel, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    steps = 0
    for batch in loader:
        out = model(
            batch["input_ids"].to(device),
            batch["target_ids"].to(device),
            batch["lengths"],
            batch["mask_positions"].to(device),
        )
        total += float(out["loss"].item())
        steps += 1
    return total / max(steps, 1)
