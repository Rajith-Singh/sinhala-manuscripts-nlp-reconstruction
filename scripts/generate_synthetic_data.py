#!/usr/bin/env python3
"""
Generate synthetic unspaced→segmented BMES training pairs.

Usage:
    python scripts/generate_synthetic_data.py
    python scripts/generate_synthetic_data.py --max-jathaka 1000 --max-swabasha 2000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sinhala_nlp.config import SYNTHETIC_DATA_DIR
from sinhala_nlp.preprocessing.synthetic_data import build_and_save_synthetic_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Sinhala segmentation training data"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SYNTHETIC_DATA_DIR,
        help="Directory for JSONL / CoNLL outputs",
    )
    parser.add_argument(
        "--max-jathaka",
        type=int,
        default=5000,
        help="Max Jathaka sentences to include",
    )
    parser.add_argument(
        "--max-swabasha",
        type=int,
        default=10000,
        help="Max Swabasha sliding windows",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Validation split ratio",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    args = parser.parse_args()

    print("Generating synthetic segmentation dataset …")
    paths = build_and_save_synthetic_data(
        output_dir=args.output_dir,
        max_jathaka=args.max_jathaka,
        max_swabasha_windows=args.max_swabasha,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    for name, path in paths.items():
        print(f"  {name}: {path}")

    print("Done.")


if __name__ == "__main__":
    main()
