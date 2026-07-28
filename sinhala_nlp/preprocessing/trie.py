"""
Memory-efficient Trie for Sinhala dictionary lookup.

Supports exact match, prefix search, longest-prefix segmentation, and
optional pickle serialization for fast reload.
"""

from __future__ import annotations

import csv
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from sinhala_nlp.config import DICTIONARY_CSV, POS_PATTERNS, TRIE_PATH
from sinhala_nlp.preprocessing.normalization import normalize_sinhala_text

# POS tags embedded in dictionary glosses, e.g. [නා.], [වි.]
POS_TAG_RE = re.compile(r"\[([^\]]+)\]")


@dataclass
class DictionaryEntry:
    """Single lexicon record linked to one surface lemma form."""

    lemma: str
    definition: str
    pos_type: str = "unknown"
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, str]:
        return {
            "lemma": self.lemma,
            "definition": self.definition,
            "pos_type": self.pos_type,
        }


class TrieNode:
    """Trie node using a dict of children for sparse Sinhala alphabets."""

    __slots__ = ("children", "entries")

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.entries: list[DictionaryEntry] = []


class SinhalaTrie:
    """
    Prefix tree indexed by Unicode code points (Python str characters).

    Multiple dictionary lemmas sharing a prefix share path compression only
    at the character level; terminal nodes store full ``DictionaryEntry``
    lists to support homographs.
    """

    def __init__(self) -> None:
        self.root = TrieNode()
        self._entry_count = 0
        self._lemma_index: dict[str, list[DictionaryEntry]] = {}

    @property
    def entry_count(self) -> int:
        return self._entry_count

    def insert(self, word: str, entry: DictionaryEntry) -> None:
        """Insert *word* with associated lexicon metadata."""
        if not word:
            return

        node = self.root
        for ch in word:
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.entries.append(entry)
        self._entry_count += 1

        bucket = self._lemma_index.setdefault(entry.lemma, [])
        if entry not in bucket:
            bucket.append(entry)

    def search_exact(self, word: str) -> list[DictionaryEntry]:
        """Return all entries for an exact key match."""
        node = self._traverse(word)
        return list(node.entries) if node else []

    def has_prefix(self, prefix: str) -> bool:
        """True if any dictionary key starts with *prefix*."""
        return self._traverse(prefix) is not None

    def prefix_entries(self, prefix: str, limit: int = 50) -> list[DictionaryEntry]:
        """Collect up to *limit* entries under nodes reachable from *prefix*."""
        node = self._traverse(prefix)
        if node is None:
            return []

        results: list[DictionaryEntry] = []
        stack: list[TrieNode] = [node]
        while stack and len(results) < limit:
            current = stack.pop()
            results.extend(current.entries)
            stack.extend(current.children.values())
        return results[:limit]

    def longest_prefix_at(
        self, text: str, start: int = 0
    ) -> tuple[str, list[DictionaryEntry]] | None:
        """
        Greedy longest dictionary match from *start* in *text*.

        Returns (matched_string, entries) or None if no match.
        """
        node = self.root
        best: tuple[str, list[DictionaryEntry]] | None = None
        matched_chars: list[str] = []

        for idx in range(start, len(text)):
            ch = text[idx]
            if ch not in node.children:
                break
            node = node.children[ch]
            matched_chars.append(ch)
            if node.entries:
                best = ("".join(matched_chars), list(node.entries))

        return best

    def segment_greedy(self, unspaced: str) -> list[tuple[str, list[DictionaryEntry]]]:
        """
        Greedy left-to-right word segmentation using longest-prefix lookup.

        Unknown spans are emitted as single-character fallback tokens.
        """
        segments: list[tuple[str, list[DictionaryEntry]]] = []
        i = 0
        n = len(unspaced)

        while i < n:
            match = self.longest_prefix_at(unspaced, i)
            if match is None:
                segments.append((unspaced[i], []))
                i += 1
                continue

            token, entries = match
            segments.append((token, entries))
            i += len(token)

        return segments

    def iter_lemmas(self) -> Iterator[str]:
        yield from self._lemma_index.keys()

    def lookup_lemma(self, lemma: str) -> list[DictionaryEntry]:
        """Exact lemma lookup via hash index (O(1))."""
        return list(self._lemma_index.get(lemma, []))

    def save(self, path: str | Path = TRIE_PATH) -> Path:
        """Persist trie to disk via pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path: str | Path = TRIE_PATH) -> SinhalaTrie:
        """Load a previously serialized trie."""
        with open(path, "rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SinhalaTrie at {path}, got {type(obj)}")
        return obj

    def _traverse(self, key: str) -> TrieNode | None:
        node = self.root
        for ch in key:
            if ch not in node.children:
                return None
            node = node.children[ch]
        return node


def extract_pos_type(meaning: str) -> str:
    """
    Parse the first POS tag from a dictionary gloss.

    Example: ``[නා.] ගස`` → ``noun``; ``[නා.ප්‍ර.]`` → ``proper_noun``.
    """
    for match in POS_TAG_RE.finditer(meaning):
        tag = match.group(1).strip()
        # Longest matching abbreviation first
        for abbrev in sorted(POS_PATTERNS, key=len, reverse=True):
            if tag.startswith(abbrev) or tag == abbrev.rstrip("."):
                return POS_PATTERNS[abbrev]
        if "නා" in tag:
            return "noun"
        if "ක්‍රි" in tag or "ක්‍රිය" in tag:
            return "verb"
        if "වි" in tag:
            return "adjective"
    return "unknown"


def _split_surface_forms(word_field: str) -> list[str]:
    """
    Split dictionary headword field into surface forms.

    Handles comma-separated lemmas: ``"අංක, අඞ්ක"`` → two forms.
    """
    parts = re.split(r"\s*,\s*", word_field.strip())
    forms: list[str] = []
    for part in parts:
        normalized = normalize_sinhala_text(part, collapse_whitespace=True)
        if normalized:
            forms.append(normalized)
    return forms


def build_trie_from_csv(
    csv_path: str | Path = DICTIONARY_CSV,
    *,
    max_rows: int | None = None,
) -> SinhalaTrie:
    """
    Build ``SinhalaTrie`` from the Sinhala-to-Sinhala dictionary CSV.

    CSV schema: ``Word,Meaning`` with multi-line quoted meanings.
    """
    csv_path = Path(csv_path)
    trie = SinhalaTrie()
    rows_read = 0

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if max_rows is not None and rows_read >= max_rows:
                break

            # Handle BOM-prefixed or alternate header keys gracefully
            word_field = (
                row.get("Word")
                or row.get("\ufeffWord")
                or (row.get(reader.fieldnames[0]) if reader.fieldnames else "")
                or ""
            ).strip()
            meaning = (row.get("Meaning") or "").strip()
            if not word_field or not meaning:
                continue

            surface_forms = _split_surface_forms(word_field)
            if not surface_forms:
                continue

            primary_lemma = surface_forms[0]
            pos_type = extract_pos_type(meaning)
            aliases = tuple(surface_forms[1:])

            entry = DictionaryEntry(
                lemma=primary_lemma,
                definition=meaning,
                pos_type=pos_type,
                aliases=aliases,
            )

            for form in surface_forms:
                trie.insert(form, entry)

            rows_read += 1

    return trie


def build_and_save_trie(
    csv_path: str | Path = DICTIONARY_CSV,
    output_path: str | Path = TRIE_PATH,
    *,
    max_rows: int | None = None,
) -> SinhalaTrie:
    """Convenience: build from CSV and persist pickle."""
    trie = build_trie_from_csv(csv_path, max_rows=max_rows)
    trie.save(output_path)
    return trie
