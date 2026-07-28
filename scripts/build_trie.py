#!/usr/bin/env python3
"""
Build the Sinhala dictionary Trie from CSV and save to disk.

Usage:
    python scripts/build_trie.py
    python scripts/build_trie.py --max-rows 10000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sinhala_nlp.config import DICTIONARY_CSV, TRIE_PATH
from sinhala_nlp.preprocessing.trie import build_and_save_trie


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Sinhala dictionary Trie")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DICTIONARY_CSV,
        help="Path to sinhala_dictionary.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=TRIE_PATH,
        help="Output pickle path for serialized trie",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Limit rows for quick testing (default: all rows)",
    )
    args = parser.parse_args()

    print(f"Building trie from {args.csv} ...")
    trie = build_and_save_trie(
        csv_path=args.csv,
        output_path=args.output,
        max_rows=args.max_rows,
    )
    print(f"Inserted {trie.entry_count:,} lexicon entries")
    print(f"Saved trie → {args.output}")

    # Sanity checks
    sample = trie.search_exact("අ")
    if sample:
        print(f"Sample lookup 'අ': {sample[0].definition[:60]}…")


if __name__ == "__main__":
    main()
