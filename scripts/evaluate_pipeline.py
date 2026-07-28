#!/usr/bin/env python3
"""
Pipeline Evaluation and Verification Script.
Evaluates:
  1. Task 1: Segmentation (precision, recall, F1, CER)
  2. Task 2: Predictions (next character/word and infilling)
  3. Task 3: Keyword mapping (Trie exact match and Word2Vec fallback)
  4. Task 4: POS tagging and Morphological classification metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sinhala_nlp.config import SYNTHETIC_DATA_DIR, TRIE_PATH
from sinhala_nlp.preprocessing.synthetic_data import tokens_to_bmes
from sinhala_nlp.preprocessing.trie import SinhalaTrie
from sinhala_nlp.evaluation.metrics import compute_segmentation_metrics, character_error_rate
from sinhala_nlp.pipeline import SinhalaNLPAnalyzer
from sinhala_nlp.models.pos_tagger import TAG2ID


def evaluate_pipeline(max_examples: int = 100) -> None:
    print("Initializing pipeline for evaluation...")
    analyzer = SinhalaNLPAnalyzer()
    analyzer.initialize()
    
    val_path = SYNTHETIC_DATA_DIR / "val.jsonl"
    if not val_path.exists():
        print(f"Error: Validation file '{val_path}' not found. Run Module 1 first.")
        sys.exit(1)

    print(f"\nEvaluating pipeline on validation set (max {max_examples} sentences)...")
    
    # Validation loop
    seg_metrics_list = []
    pos_correct = 0
    pos_total = 0
    
    # Read validation data
    examples = []
    with open(val_path, "r", encoding="utf-8") as handle:
        for line in handle:
            examples.append(json.loads(line))
            if len(examples) >= max_examples:
                break

    for idx, ex in enumerate(examples, start=1):
        gold_tokens = ex["gold_tokens"]
        unspaced = ex["unspaced"]
        
        # 1. Run pipeline
        out = analyzer.analyze(unspaced)
        pred_tokens = out["segmented_tokens"]
        
        # 2. Evaluate segmentation
        _, gold_bmes = tokens_to_bmes(gold_tokens)
        pred_bmes = out["bmes_tags"]
        
        metrics = compute_segmentation_metrics(
            pred_tokens,
            gold_tokens,
            predicted_tags=pred_bmes,
            gold_tags=gold_bmes,
            predicted_unspaced=unspaced,
            gold_unspaced=unspaced
        )
        seg_metrics_list.append(metrics)
        
        # 3. Evaluate POS tagging accuracy
        # Align gold POS tags via exact lookup in the Trie (silver standard gold reference)
        gold_pos = []
        for g_tok in gold_tokens:
            entries = analyzer.trie.search_exact(g_tok)
            gold_pos.append(entries[0].pos_type if (entries and entries[0].pos_type in TAG2ID) else "unknown")
            
        pred_pos_map = {item["token"]: item["pos"] for item in out["morpho_tags"]}
        
        # Compare overlapping words
        for g_tok, g_tag in zip(gold_tokens, gold_pos):
            p_tag = pred_pos_map.get(g_tok, "unknown")
            if g_tag == p_tag:
                pos_correct += 1
            pos_total += 1

    # Aggregate segmentation metrics
    avg_precision = sum(m["precision"] for m in seg_metrics_list) / len(seg_metrics_list)
    avg_recall = sum(m["recall"] for m in seg_metrics_list) / len(seg_metrics_list)
    avg_f1 = sum(m["f1"] for m in seg_metrics_list) / len(seg_metrics_list)
    avg_cer = sum(m.get("cer", 0) for m in seg_metrics_list) / len(seg_metrics_list)
    
    pos_accuracy = pos_correct / max(1, pos_total)

    print("\n================ EVALUATION SUMMARY ================")
    print(f"Task 1 (Segmentation):")
    print(f"  Token Precision:  {avg_precision:.4f}")
    print(f"  Token Recall:     {avg_recall:.4f}")
    print(f"  Token F1-Score:   {avg_f1:.4f}")
    print(f"  Character Error Rate (CER): {avg_cer:.4f}")
    print(f"\nTask 4 (Part-of-Speech Tagging):")
    print(f"  Aligned Tag Accuracy: {pos_accuracy:.4f}")
    
    print("\n================ FUNCTIONAL COMPONENT DEMO ================")
    # Demo Task 2: Infilling/Predictions
    infill_text = "ශාක්‍ය▁▁ල▁ිලකවූ"
    print(f"\nTask 2 Demo (Character Infilling):")
    print(f"  Input with masks: '{infill_text}'")
    demo_out = analyzer.analyze(infill_text)
    print(f"  Infilled text:    '{demo_out['predictions'].get('character_infill', '')}'")
    
    mask_word_text = "ශාක්‍ය [MASK] තිලකවූ පරදුක්ඛ දුක්ඛිතවූ"
    print(f"\nTask 2 Demo (Word MLM Prediction):")
    print(f"  Input with mask:  '{mask_word_text}'")
    demo_out2 = analyzer.analyze(mask_word_text)
    print("  Predicted candidate words:")
    for i, w in enumerate(demo_out2['predictions'].get('word_completion', []), 1):
        print(f"    {i}. {w['token_str']} (Score: {w['score']:.4f})")

    # Demo Task 3: Keyword Extraction & Trie + Embedding Fallback
    demo_text = "පරදුක්ඛ දුක්ඛිතවූ කරුණානිධාන වූ මෛත්‍රී සිද්ධිය"
    print(f"\nTask 3 Demo (Keyword Mapping & Word Embedding Fallback):")
    print(f"  Input text: '{demo_text}'")
    demo_out3 = analyzer.analyze(demo_text)
    print("  Extracted Keywords & Dictionary Mappings:")
    for kw_entry in demo_out3["extracted_keywords"]:
        print(f"    - Word:       '{kw_entry['keyword']}'")
        print(f"      Lemma:      '{kw_entry['lemma']}'")
        print(f"      POS Type:   {kw_entry['pos_type']}")
        print(f"      Match Type: {kw_entry['match_type']}")
        if "w2v_synonym" in kw_entry:
            print(f"      W2V Syn:    '{kw_entry['w2v_synonym']}' (Sim: {kw_entry['w2v_similarity']:.4f})")
        print(f"      Definition: {kw_entry['definition'][:100]}...")


if __name__ == "__main__":
    evaluate_pipeline(max_examples=100)
