#!/usr/bin/env python3
"""
Module 1 entry point: Unicode normalization demo, Trie build, synthetic data.

Usage:
    python scripts/run_module1.py
    python scripts/run_module1.py --quick
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sinhala_nlp.config import JATHAKA_CORPUS, SYNTHETIC_DATA_DIR, TRIE_PATH
from sinhala_nlp.preprocessing.normalization import (
    normalize_sinhala_text,
    tokenize_spaced_text,
    unspace_tokens,
)
from sinhala_nlp.preprocessing.synthetic_data import (
    build_and_save_synthetic_data,
    generate_examples_from_tokens,
    tokens_to_bmes,
)
from sinhala_nlp.preprocessing.trie import build_and_save_trie


def demo_normalization() -> None:
    """Show normalization on a noisy classical line."""
    with open(JATHAKA_CORPUS, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    raw = lines[5] if len(lines) > 5 else ""
    clean = normalize_sinhala_text(raw)
    tokens = tokenize_spaced_text(raw)[:8]
    unspaced, bmes = tokens_to_bmes(tokens)

    print("\n=== Unicode Normalization Demo ===")
    print(f"Raw (truncated): {raw[:80].strip()}…")
    print(f"Normalized:      {clean[:80]}…")
    print(f"Tokens (8):      {' | '.join(tokens)}")
    print(f"Unspaced:        {unspaced}")
    print(f"BMES:            {' '.join(bmes)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sinhala NLP Module 1")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use subset of dictionary rows and corpora for fast smoke test",
    )
    args = parser.parse_args()

    max_rows = 5000 if args.quick else None
    max_jathaka = 500 if args.quick else 5000
    max_swabasha = 1000 if args.quick else 10000

    demo_normalization()

    print("\n=== Building Dictionary Trie ===")
    trie = build_and_save_trie(max_rows=max_rows)
    print(f"Trie entries: {trie.entry_count:,} → {TRIE_PATH}")

    print("\n=== Trie Greedy Segmentation Sample ===")
    sample_text = "අපණ්ණක ජාතකය"
    sample_tokens = tokenize_spaced_text(sample_text)
    unspaced = unspace_tokens(sample_tokens)
    segments = trie.segment_greedy(unspaced)
    for token, entries in segments:
        gloss = entries[0].definition[:40] + "…" if entries else "(OOV)"
        print(f"  {token} → {gloss}")

    print("\n=== Generating Synthetic BMES Training Data ===")
    paths = build_and_save_synthetic_data(
        output_dir=SYNTHETIC_DATA_DIR,
        max_jathaka=max_jathaka,
        max_swabasha_windows=max_swabasha,
    )
    with open(paths["stats"], "r", encoding="utf-8") as f:
        stats = json.load(f)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("\nModule 1 complete.")


if __name__ == "__main__":
    main()
