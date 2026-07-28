#!/usr/bin/env python3
"""
Pipeline Training Script.
Trains TF-IDF keyword extractor, Word2Vec embeddings, and POS sequence tagger
reusing gold tokens from synthetic datasets.
"""

from __future__ import annotations

import json
import sys
import pickle
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sinhala_nlp.config import SYNTHETIC_DATA_DIR, TRIE_PATH, PROJECT_ROOT
from sinhala_nlp.preprocessing.trie import SinhalaTrie
from sinhala_nlp.models.pos_tagger import train_pos_model
from sinhala_nlp.models.keyword_extractor import SinhalaKeywordExtractor, WordEmbeddingFallback


def load_sentences_from_jsonl(path: Path) -> list[list[str]]:
    """Load pre-tokenized sentences from gold_tokens fields in JSONL."""
    sentences = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            ex = json.loads(line)
            if "gold_tokens" in ex and ex["gold_tokens"]:
                sentences.append(ex["gold_tokens"])
    return sentences


def main() -> None:
    print("=== Pipeline Model Training ===")
    
    # 1. Load data
    train_path = SYNTHETIC_DATA_DIR / "train.jsonl"
    val_path = SYNTHETIC_DATA_DIR / "val.jsonl"
    
    if not train_path.exists():
        print(f"Error: Synthetic training data '{train_path}' not found.")
        print("Please run scripts/run_module1.py first to generate datasets.")
        sys.exit(1)
        
    print("Loading segmented sentences...")
    train_sents = load_sentences_from_jsonl(train_path)
    val_sents = load_sentences_from_jsonl(val_path)
    all_sents = train_sents + val_sents
    print(f"Loaded {len(train_sents):,} train and {len(val_sents):,} validation sentences.")

    # 2. Load Dictionary Trie
    if not TRIE_PATH.exists():
        print(f"Error: Dictionary Trie '{TRIE_PATH}' not found.")
        print("Please run scripts/run_module1.py or build_trie.py first.")
        sys.exit(1)
    print("Loading dictionary Trie...")
    trie = SinhalaTrie.load(TRIE_PATH)

    # 3. Train Word2Vec
    w2v_path = PROJECT_ROOT / "outputs" / "models" / "word2vec.model"
    w2v_path.parent.mkdir(parents=True, exist_ok=True)
    print("\n--- Training Word2Vec Embeddings ---")
    fallback = WordEmbeddingFallback()
    fallback.train_word2vec(all_sents, w2v_path)

    # 4. Train & Save TF-IDF keyword extractor
    print("\n--- Training TF-IDF Keyword Extractor ---")
    extractor = SinhalaKeywordExtractor()
    documents = [" ".join(sent) for sent in all_sents]
    extractor.train(documents)
    
    # Save the extractor instance using pickle
    extractor_path = PROJECT_ROOT / "outputs" / "models" / "keyword_extractor.pkl"
    with open(extractor_path, "wb") as handle:
        pickle.dump(extractor, handle)
    print(f"✓ Saved TF-IDF Keyword Extractor → {extractor_path}")

    # 5. Train POS Sequence Tagger
    pos_tagger_path = PROJECT_ROOT / "outputs" / "models" / "pos_tagger" / "pos_tagger.pt"
    print("\n--- Training POS Sequence Tagger ---")
    # Train POS tagger for 5 epochs (fast, ~1-2 mins on cpu/mac)
    train_pos_model(
        tokenized_sentences=all_sents,
        trie=trie,
        output_path=pos_tagger_path,
        epochs=3,
        batch_size=32
    )

    print("\n=== All Pipeline Models Trained Successfully! ===")


if __name__ == "__main__":
    main()
