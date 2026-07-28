"""Character vocabulary for Sinhala sequence models."""

from __future__ import annotations

import json
from pathlib import Path

from sinhala_nlp.config import SINHALA_CHAR_END, SINHALA_CHAR_START

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
MASK_TOKEN = "<MASK>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, MASK_TOKEN, SOS_TOKEN, EOS_TOKEN]


class CharVocabulary:
    """Map Unicode characters to integer ids with Sinhala-aware defaults."""

    def __init__(self) -> None:
        self.token2id: dict[str, int] = {}
        self.id2token: dict[int, str] = {}
        for idx, tok in enumerate(SPECIAL_TOKENS):
            self.token2id[tok] = idx
            self.id2token[idx] = tok
        self._next_id = len(SPECIAL_TOKENS)

    @property
    def pad_id(self) -> int:
        return self.token2id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token2id[UNK_TOKEN]

    @property
    def mask_id(self) -> int:
        return self.token2id[MASK_TOKEN]

    @property
    def sos_id(self) -> int:
        return self.token2id[SOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token2id[EOS_TOKEN]

    def __len__(self) -> int:
        return len(self.token2id)

    def add_char(self, ch: str) -> int:
        if ch not in self.token2id:
            self.token2id[ch] = self._next_id
            self.id2token[self._next_id] = ch
            self._next_id += 1
        return self.token2id[ch]

    def encode(self, text: str, *, add_sos_eos: bool = False) -> list[int]:
        ids = [self.token2id.get(ch, self.unk_id) for ch in text]
        if add_sos_eos:
            return [self.sos_id, *ids, self.eos_id]
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        chars: list[str] = []
        for idx in ids:
            tok = self.id2token.get(idx, UNK_TOKEN)
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            chars.append(tok)
        return "".join(chars)

    def build_from_texts(self, texts: list[str], min_freq: int = 1) -> None:
        from collections import Counter

        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(text)

        for ch, freq in counts.items():
            if freq >= min_freq:
                self.add_char(ch)

        # Ensure full Sinhala block coverage for OOV robustness
        for code in range(SINHALA_CHAR_START, SINHALA_CHAR_END + 1):
            self.add_char(chr(code))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.token2id, handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> CharVocabulary:
        vocab = cls()
        with open(path, "r", encoding="utf-8") as handle:
            token2id = json.load(handle)
        vocab.token2id = token2id
        vocab.id2token = {int(v): k for k, v in token2id.items()}
        vocab._next_id = max(vocab.id2token) + 1 if vocab.id2token else len(SPECIAL_TOKENS)
        return vocab
