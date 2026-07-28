"""
Synthetic training data for unspaced character sequence segmentation.

Generates (unspaced_stream, BMES_labels, gold_tokens) triples from spaced
corpora (Jathaka Katha Potha, Swabasha) and optional dictionary-backed
morpheme boundaries.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from sinhala_nlp.config import (
    BMES_ID2TAG,
    BMES_TAG2ID,
    JATHAKA_CORPUS,
    SWABASHA_CORPUS,
    SYNTHETIC_DATA_DIR,
)
from sinhala_nlp.preprocessing.normalization import (
    detect_file_encoding,
    detokenize,
    normalize_sinhala_text,
    tokenize_spaced_text,
    unspace_tokens,
)
from sinhala_nlp.preprocessing.trie import SinhalaTrie


@dataclass
class SegmentationExample:
    """One training instance for character-level BMES tagging."""

    unspaced: str
    bmes_tags: list[str]
    gold_tokens: list[str]
    source: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def char_labels(self) -> list[int]:
        return [BMES_TAG2ID[t] for t in self.bmes_tags]


def tokens_to_bmes(tokens: list[str]) -> tuple[str, list[str]]:
    """
    Convert spaced tokens to unspaced text and per-character BMES tags.

    BMES scheme:
      - Single-character token → S
      - Multi-character token  → B, M…, E
    """
    bmes: list[str] = []
    for token in tokens:
        length = len(token)
        if length == 1:
            bmes.append("S")
        elif length == 2:
            bmes.extend(["B", "E"])
        else:
            bmes.append("B")
            bmes.extend(["M"] * (length - 2))
            bmes.append("E")

    unspaced = unspace_tokens(tokens)
    if len(unspaced) != len(bmes):
        raise ValueError(
            f"BMES length mismatch: {len(unspaced)} chars vs {len(bmes)} tags"
        )
    return unspaced, bmes


def bmes_to_tokens(unspaced: str, tags: list[str]) -> list[str]:
    """Decode BMES tag sequence back into word tokens."""
    if len(unspaced) != len(tags):
        raise ValueError("Text and tag lengths must match")

    tokens: list[str] = []
    current: list[str] = []

    for ch, tag in zip(unspaced, tags):
        if tag == "S":
            if current:
                tokens.append("".join(current))
                current = []
            tokens.append(ch)
        elif tag == "B":
            if current:
                tokens.append("".join(current))
            current = [ch]
        elif tag == "M":
            current.append(ch)
        elif tag == "E":
            current.append(ch)
            tokens.append("".join(current))
            current = []
        else:
            raise ValueError(f"Unknown BMES tag: {tag}")

    if current:
        tokens.append("".join(current))
    return tokens


def load_jathaka_sentences(
    path: Path = JATHAKA_CORPUS,
    *,
    min_tokens: int = 3,
    max_tokens: int = 40,
) -> Iterator[list[str]]:
    """
    Yield tokenized sentences from the classical Jathaka corpus.

    Skips header noise and lines without sufficient Sinhala content.
    """
    encoding = detect_file_encoding(str(path))
    with open(path, "r", encoding=encoding, errors="replace") as handle:
        for line_no, line in enumerate(handle, start=1):
            if line_no <= 3:
                continue
            tokens = tokenize_spaced_text(line)
            if min_tokens <= len(tokens) <= max_tokens:
                yield tokens


def load_swabasha_word_windows(
    path: Path = SWABASHA_CORPUS,
    *,
    window_size: int = 8,
    stride: int = 4,
    max_windows: int | None = None,
) -> Iterator[list[str]]:
    """
    Build pseudo-sentences from Swabasha word list (word,transliteration).

    The file is UTF-16 LE; each line contributes one Sinhala word token.
    """
    encoding = detect_file_encoding(str(path))
    words: list[str] = []

    with open(path, "r", encoding=encoding, errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.lower() == "word":
                continue
            # Format: sinhala_word,transliteration
            sinhala = line.split(",")[0].strip()
            sinhala = normalize_sinhala_text(sinhala, collapse_whitespace=True)
            if sinhala:
                words.append(sinhala)

    emitted = 0
    for start in range(0, len(words) - window_size + 1, stride):
        window = words[start : start + window_size]
        yield window
        emitted += 1
        if max_windows is not None and emitted >= max_windows:
            break


def corrupt_unspaced_stream(
    unspaced: str,
    *,
    drop_prob: float = 0.0,
    swap_prob: float = 0.0,
    rng: random.Random | None = None,
) -> str:
    """
    Optionally corrupt an unspaced stream for Task 2 (missing-value) data.

    With zero probabilities this is a no-op (pure segmentation gold data).
    """
    if not unspaced or (drop_prob <= 0 and swap_prob <= 0):
        return unspaced

    rng = rng or random.Random()
    chars = list(unspaced)
    i = 0
    while i < len(chars):
        if drop_prob > 0 and rng.random() < drop_prob:
            chars.pop(i)
            continue
        if swap_prob > 0 and i + 1 < len(chars) and rng.random() < swap_prob:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            i += 2
            continue
        i += 1
    return "".join(chars)


def generate_examples_from_tokens(
    tokens: list[str],
    *,
    source: str,
    trie: SinhalaTrie | None = None,
) -> SegmentationExample:
    """Create one ``SegmentationExample`` from gold tokens."""
    unspaced, bmes = tokens_to_bmes(tokens)
    return SegmentationExample(
        unspaced=unspaced,
        bmes_tags=bmes,
        gold_tokens=tokens,
        source=source,
    )


def generate_synthetic_dataset(
    *,
    jathaka_path: Path = JATHAKA_CORPUS,
    swabasha_path: Path = SWABASHA_CORPUS,
    max_jathaka: int = 5000,
    max_swabasha_windows: int = 10000,
    swabasha_window: int = 8,
    seed: int = 42,
    trie: SinhalaTrie | None = None,
) -> list[SegmentationExample]:
    """
    Build combined synthetic segmentation dataset from both corpora.

    Returns a shuffled list of ``SegmentationExample`` objects.
    """
    rng = random.Random(seed)
    examples: list[SegmentationExample] = []

    for idx, tokens in enumerate(load_jathaka_sentences(jathaka_path)):
        if idx >= max_jathaka:
            break
        examples.append(generate_examples_from_tokens(tokens, source="jathaka", trie=trie))

    for tokens in load_swabasha_word_windows(
        swabasha_path,
        window_size=swabasha_window,
        max_windows=max_swabasha_windows,
    ):
        examples.append(generate_examples_from_tokens(tokens, source="swabasha", trie=trie))

    rng.shuffle(examples)
    return examples


def save_jsonl(examples: list[SegmentationExample], path: Path) -> Path:
    """Write examples as UTF-8 JSON Lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for ex in examples:
            handle.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
    return path


def save_conll(
    examples: list[SegmentationExample],
    path: Path,
) -> Path:
    """
    Write character-level CoNLL-style file for sequence tagger training.

    Format per line: ``CHAR<TAB>BMES``; blank line between sentences.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for ex in examples:
            for ch, tag in zip(ex.unspaced, ex.bmes_tags):
                handle.write(f"{ch}\t{tag}\n")
            handle.write("\n")
    return path


def train_val_split(
    examples: list[SegmentationExample],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[SegmentationExample], list[SegmentationExample]]:
    """Shuffle-split examples into train and validation sets."""
    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    split_at = max(1, int(len(shuffled) * (1.0 - val_ratio)))
    return shuffled[:split_at], shuffled[split_at:]


def build_and_save_synthetic_data(
    output_dir: Path = SYNTHETIC_DATA_DIR,
    *,
    max_jathaka: int = 5000,
    max_swabasha_windows: int = 10000,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Path]:
    """
    End-to-end synthetic data builder for Module 1.

    Writes train/val JSONL and CoNLL under *output_dir*.
    """
    examples = generate_synthetic_dataset(
        max_jathaka=max_jathaka,
        max_swabasha_windows=max_swabasha_windows,
        seed=seed,
    )
    train, val = train_val_split(examples, val_ratio=val_ratio, seed=seed)

    paths = {
        "train_jsonl": save_jsonl(train, output_dir / "train.jsonl"),
        "val_jsonl": save_jsonl(val, output_dir / "val.jsonl"),
        "train_conll": save_conll(train, output_dir / "train.conll"),
        "val_conll": save_conll(val, output_dir / "val.conll"),
        "stats": output_dir / "stats.json",
    }

    stats = {
        "total_examples": len(examples),
        "train_examples": len(train),
        "val_examples": len(val),
        "total_characters": sum(len(e.unspaced) for e in examples),
        "sources": {
            "jathaka": sum(1 for e in examples if e.source == "jathaka"),
            "swabasha": sum(1 for e in examples if e.source == "swabasha"),
        },
        "bmes_tag_vocab": BMES_ID2TAG,
    }
    with open(paths["stats"], "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    return paths
