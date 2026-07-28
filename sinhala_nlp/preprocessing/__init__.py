"""Data preprocessing: normalization, trie indexing, synthetic segmentation data."""

from sinhala_nlp.preprocessing.normalization import (
    normalize_sinhala_text,
    tokenize_spaced_text,
    unspace_tokens,
)
from sinhala_nlp.preprocessing.synthetic_data import (
    SegmentationExample,
    bmes_to_tokens,
    build_and_save_synthetic_data,
    generate_synthetic_dataset,
    tokens_to_bmes,
)
from sinhala_nlp.preprocessing.trie import (
    DictionaryEntry,
    SinhalaTrie,
    build_and_save_trie,
    build_trie_from_csv,
)

__all__ = [
    "DictionaryEntry",
    "SegmentationExample",
    "SinhalaTrie",
    "bmes_to_tokens",
    "build_and_save_synthetic_data",
    "build_and_save_trie",
    "build_trie_from_csv",
    "generate_synthetic_dataset",
    "normalize_sinhala_text",
    "tokenize_spaced_text",
    "tokens_to_bmes",
    "unspace_tokens",
]
