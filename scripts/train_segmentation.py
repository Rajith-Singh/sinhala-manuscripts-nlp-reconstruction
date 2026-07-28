#!/usr/bin/env python3
"""Train CharBiLSTM-CRF segmentation model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sinhala_nlp.config import SEGMENTER_DIR, SYNTHETIC_DATA_DIR
from sinhala_nlp.training.train_models import train_segmenter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=SYNTHETIC_DATA_DIR / "train.jsonl")
    parser.add_argument("--val", type=Path, default=SYNTHETIC_DATA_DIR / "val.jsonl")
    parser.add_argument("--output", type=Path, default=SEGMENTER_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    result = train_segmenter(
        train_path=args.train,
        val_path=args.val,
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )
    print(f"Saved checkpoint → {result['checkpoint']}")


if __name__ == "__main__":
    main()
