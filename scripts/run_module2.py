#!/usr/bin/env python3
"""
Module 2: Train models, run hybrid segmentation, char LM, morph tagging.

Usage:
    python scripts/run_module2.py --quick
    python scripts/run_module2.py --epochs 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sinhala_nlp.config import (
    CHAR_LM_DIR,
    SEGMENTER_DIR,
    SYNTHETIC_DATA_DIR,
    TRIE_PATH,
)
from sinhala_nlp.evaluation.metrics import compute_segmentation_metrics
from sinhala_nlp.models.char_bilstm_crf import CharBiLSTMCRF
from sinhala_nlp.models.char_lm import CharLanguageModel
from sinhala_nlp.models.hybrid_segmenter import HybridSegmenter
from sinhala_nlp.models.morph_tagger import MorphologicalTagger
from sinhala_nlp.preprocessing.normalization import normalize_sinhala_text, unspace_tokens
from sinhala_nlp.preprocessing.synthetic_data import tokens_to_bmes
from sinhala_nlp.preprocessing.trie import SinhalaTrie
from sinhala_nlp.training.train_models import train_char_lm, train_segmenter


def demo_inference(
    segmenter: HybridSegmenter,
    char_lm: CharLanguageModel,
    morph: MorphologicalTagger,
    vocab,
) -> None:
    sample = normalize_sinhala_text(
        "ශාක්‍ය කුල තිලකවූ පරදුක්ඛ දුක්ඛිතවූ කරුණානිධාන වූ"
    )
    tokens = sample.split()
    unspaced = unspace_tokens(tokens)

    print("\n=== Hybrid Segmentation ===")
    result = segmenter.segment(unspaced)
    print(f"Unspaced: {unspaced[:60]}…")
    print(f"Tokens:   {' | '.join(result.tokens[:10])}")
    print(f"Trie hits: {result.trie_hits}, Neural-only spans: {result.neural_only}")

    _, gold_bmes = tokens_to_bmes(tokens)
    metrics = compute_segmentation_metrics(
        result.tokens,
        tokens,
        predicted_tags=result.bmes_tags,
        gold_tags=gold_bmes,
        predicted_unspaced=unspaced,
        gold_unspaced=unspaced,
    )
    print(f"Metrics:  {json.dumps({k: round(v, 4) for k, v in metrics.items()}, ensure_ascii=False)}")

    print("\n=== Next-Character Prediction ===")
    prefix = unspaced[:8]
    candidates = char_lm.predict_next_char(prefix, vocab, top_k=5)
    for ch, prob in candidates:
        print(f"  P({ch!r} | '{prefix}') = {prob:.4f}")

    print("\n=== Morphological Tagging (sample tokens) ===")
    for tag in morph.analyze_tokens(result.tokens[:6]):
        print(f"  {json.dumps(tag, ensure_ascii=False)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sinhala NLP Module 2")
    parser.add_argument("--quick", action="store_true", help="Fewer epochs for smoke test")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true", help="Load existing checkpoints")
    args = parser.parse_args()

    epochs = args.epochs or (2 if args.quick else 5)
    batch_seg = 16 if args.quick else 32

    if not (SYNTHETIC_DATA_DIR / "train.jsonl").exists():
        print("Synthetic data not found. Run Module 1 first:")
        print("  python scripts/run_module1.py --quick")
        sys.exit(1)

    if not args.skip_train:
        print(f"=== Training CharBiLSTM-CRF ({epochs} epochs) ===")
        train_segmenter(epochs=epochs, batch_size=batch_seg)

        print(f"\n=== Training Char LM ({epochs} epochs) ===")
        train_char_lm(epochs=epochs, batch_size=64 if not args.quick else 32)

    print("\n=== Loading Models ===")
    seg_model, vocab = CharBiLSTMCRF.load_checkpoint(SEGMENTER_DIR / "segmenter.pt")
    char_lm, _ = CharLanguageModel.load_checkpoint(CHAR_LM_DIR / "char_lm.pt")

    trie = SinhalaTrie.load(TRIE_PATH) if TRIE_PATH.exists() else SinhalaTrie()
    segmenter = HybridSegmenter(trie, seg_model, vocab)
    morph = MorphologicalTagger(trie)

    demo_inference(segmenter, char_lm, morph, vocab)
    print("\nModule 2 complete.")


if __name__ == "__main__":
    main()
