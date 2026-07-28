"""
Sinhala Unicode normalization utilities.

Handles ZWJ/ZWNJ, virama (kombuva) sequences, legacy typing artifacts in
classical corpora, and consistent NFC normalization for downstream models.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from sinhala_nlp.config import SINHALA_CHAR_END, SINHALA_CHAR_START

# Invisible / format characters that should be stripped or canonicalized
ZERO_WIDTH_CHARS = {
    "\u200b": "",  # zero-width space
    "\u200c": "\u200c",  # ZWNJ — preserve (blocks ligatures in Sinhala)
    "\u200d": "\u200d",  # ZWJ — preserve (required for some conjuncts)
    "\ufeff": "",  # BOM as character
}

# Legacy artifacts common in digitized classical texts
LEGACY_REPLACEMENTS = {
    "`": "",
    "?": "",
    "\u00a0": " ",  # non-breaking space
    "\r": "",
}

# Sinhala virama (kombuva) — al-lakuna
VIRAMA = "\u0dca"

# Vowel signs that attach to consonant + virama clusters
SINHALA_VOWEL_SIGNS = frozenset(
    "\u0dcf\u0dd0\u0dd1\u0dd2\u0dd3\u0dd4\u0dd6\u0dd8\u0dd9\u0dda\u0ddb\u0ddc\u0ddd\u0dde\u0ddf"
)

SINHALA_LETTER_RE = re.compile(r"[\u0d80-\u0dff]+")
WHITESPACE_RE = re.compile(r"\s+")


def is_sinhala_char(ch: str) -> bool:
    """Return True if *ch* is in the Sinhala Unicode block."""
    if len(ch) != 1:
        return False
    code = ord(ch)
    return SINHALA_CHAR_START <= code <= SINHALA_CHAR_END


def normalize_unicode(text: str, form: str = "NFC") -> str:
    """Apply Unicode normalization (default NFC) to *text*."""
    return unicodedata.normalize(form, text)


def strip_zero_width(text: str, keep_zwj_zwnj: bool = True) -> str:
    """
    Remove zero-width spaces and BOM; optionally retain ZWJ/ZWNJ.

    Sinhala orthography uses ZWJ/ZWNJ for certain conjuncts and
    explicit non-ligation; these are kept by default.
    """
    out: list[str] = []
    for ch in text:
        if ch in ZERO_WIDTH_CHARS:
            replacement = ZERO_WIDTH_CHARS[ch]
            if keep_zwj_zwnj and ch in ("\u200c", "\u200d"):
                out.append(replacement)
            elif replacement:
                out.append(replacement)
        else:
            out.append(ch)
    return "".join(out)


def remove_legacy_artifacts(text: str) -> str:
    """Remove common OCR / legacy typing noise from classical corpora."""
    for old, new in LEGACY_REPLACEMENTS.items():
        text = text.replace(old, new)
    return text


def canonicalize_kombuva_sequences(text: str) -> str:
    """
    Normalize virama (kombuva) + vowel sign clusters.

    Ensures each vowel sign immediately follows its consonant+virama base
    without stray combining marks between them.
    """
    chars = list(text)
    i = 0
    while i < len(chars):
        if chars[i] == VIRAMA and i > 0:
            # Collapse duplicate viramas
            while i + 1 < len(chars) and chars[i + 1] == VIRAMA:
                del chars[i + 1]
            # Move vowel sign right after virama if separated by format chars
            j = i + 1
            while j < len(chars) and chars[j] in ("\u200c", "\u200d"):
                j += 1
            if j < len(chars) and chars[j] in SINHALA_VOWEL_SIGNS and j != i + 1:
                vowel = chars.pop(j)
                chars.insert(i + 1, vowel)
        i += 1
    return "".join(chars)


def normalize_sinhala_text(
    text: str,
    *,
    lowercase: bool = False,
    collapse_whitespace: bool = True,
    remove_non_sinhala_punct: bool = False,
) -> str:
    """
    Full Sinhala text normalization pipeline.

    Steps: legacy cleanup → zero-width handling → NFC → kombuva
    canonicalization → optional whitespace collapse.
    """
    if not text:
        return ""

    text = remove_legacy_artifacts(text)
    text = strip_zero_width(text, keep_zwj_zwnj=True)
    text = normalize_unicode(text, form="NFC")
    text = canonicalize_kombuva_sequences(text)

    if collapse_whitespace:
        text = WHITESPACE_RE.sub(" ", text).strip()

    if remove_non_sinhala_punct:
        text = _filter_to_sinhala_and_spaces(text)

    if lowercase:
        text = text.lower()

    return text


def _filter_to_sinhala_and_spaces(text: str) -> str:
    """Keep Sinhala letters, ZWJ/ZWNJ, virama, vowel signs, and whitespace."""
    allowed = set(SINHALA_VOWEL_SIGNS) | {VIRAMA, "\u200c", "\u200d", " "}
    return "".join(ch for ch in text if is_sinhala_char(ch) or ch in allowed)


def tokenize_spaced_text(text: str) -> list[str]:
    """
    Split normalized spaced text into word tokens.

    Filters empty tokens and strips edge punctuation from tokens while
    retaining internal ZWJ/ZWNJ.
    """
    normalized = normalize_sinhala_text(text)
    tokens: list[str] = []
    for raw in normalized.split():
        token = raw.strip(".,;:!?\"'()[]{}«»")
        if token and SINHALA_LETTER_RE.search(token):
            tokens.append(token)
    return tokens


def detokenize(tokens: Iterable[str]) -> str:
    """Join tokens with single spaces."""
    return " ".join(tokens)


def unspace_tokens(tokens: Iterable[str]) -> str:
    """Produce a continuous unspaced character stream from tokens."""
    return "".join(tokens)


def detect_file_encoding(path: str) -> str:
    """Detect UTF-16 LE/BE or UTF-8 from BOM for corpus files."""
    with open(path, "rb") as handle:
        bom = handle.read(4)
    if bom.startswith(b"\xff\xfe"):
        return "utf-16-le"
    if bom.startswith(b"\xfe\xff"):
        return "utf-16-be"
    if bom.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    return "utf-8"
