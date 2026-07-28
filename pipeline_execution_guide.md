# Sinhala NLP Pipeline Execution & Testing Guide

This guide describes how to train, evaluate, and programmatically run each of the 4 sub-tasks of the integrated Sinhala NLP pipeline.

---

## 1. Setup & Environment
Ensure you have all dependencies installed in your Python environment:
```bash
pip install -r requirements.txt
pip install gensim transformers scikit-learn
```

---

## 2. Command Line Execution Flow

### Step 1: Preprocessing & Data Generation (Module 1)
Builds the dictionary Trie structure from the CSV dictionary and outputs synthetic training and validation files (JSONL and CoNLL formats).
```bash
python scripts/run_module1.py
```
- **Outputs created:** - Trie database: `outputs/sinhala_dictionary.trie.pkl`
  - Training dataset: `outputs/synthetic_segmentation/train.jsonl`
  - Validation dataset: `outputs/synthetic_segmentation/val.jsonl`

### Step 2: Neural Segmentation & Character Language Model Training (Module 2)
Trains the character-level BiLSTM-CRF segmenter and character-level language model.
```bash
python scripts/run_module2.py --epochs 3
```
- **Outputs created:**
  - Segmenter weights: `outputs/models/char_bilstm_crf/segmenter.pt`
  - Character LM weights: `outputs/models/char_lm/char_lm.pt`

### Step 3: Train Pipeline Models (Module 3 & POS Tagger)
Trains the Word2Vec embeddings model, fits the TF-IDF keyword extractor, compiles the silver POS training labels, and trains the neural POS sequence tagger.
```bash
python scripts/train_pipeline.py
```
- **Outputs created:**
  - Word2Vec Model: `outputs/models/word2vec.model`
  - TF-IDF Extractor: `outputs/models/keyword_extractor.pkl`
  - POS Tagger Weights: `outputs/models/pos_tagger/pos_tagger.pt`

### Step 4: Run Unified Evaluation
Runs validation sentences through the pipeline, reports Precision, Recall, F1, and Character Error Rate (CER) scores, and prints functional demos.
```bash
python scripts/evaluate_pipeline.py
```

---

## 3. Programmatic Execution & Python Test Cases

Below are the exact Python code blocks to execute and test each task programmatically.

### TASK 1: Unspaced character sequence segmentation
**Objective:** Segment a contiguous string of Sinhala characters into spaced words.

```python
import torch
from sinhala_nlp.config import TRIE_PATH, SEGMENTER_DIR
from sinhala_nlp.preprocessing.trie import SinhalaTrie
from sinhala_nlp.models.char_bilstm_crf import CharBiLSTMCRF
from sinhala_nlp.models.hybrid_segmenter import HybridSegmenter

# Initialize components
trie = SinhalaTrie.load(TRIE_PATH)
seg_model, vocab = CharBiLSTMCRF.load_checkpoint(SEGMENTER_DIR / "segmenter.pt", device=torch.device("cpu"))
segmenter = HybridSegmenter(trie, seg_model, vocab)

# Test Case
unspaced_text = "ශාක්‍යකූලතිලකවූපරදුක්ඛදුක්ඛිතවූ"
result = segmenter.segment(unspaced_text)

print("Segmented words:", result.tokens)
# Expected Output: ['ශාක්‍ය', 'කූල', 'තිලකවූ', 'පරදුක්ඛ', 'දුක්ඛිතවූ']
```

---

### TASK 2: Missing Value & next-token prediction
**Objective:** Fill in missing slots (`▁` or `[MASK]`) using Character LM and Word MLM models.

```python
from sinhala_nlp.pipeline import SinhalaNLPAnalyzer

analyzer = SinhalaNLPAnalyzer()
analyzer.initialize()

# Test Case A: Character Infilling
char_infill_input = "ශාක්‍ය▁▁ල▁ිලකවූ"
res_char = analyzer.analyze(char_infill_input)
print("Infilled string:", res_char["predictions"]["character_infill"])
# Expected Output: 'ශාක්‍ය්යල්ිලකවූ'

# Test Case B: Word Mask Prediction
word_mask_input = "ශාක්‍ය [MASK] තිලකවූ පරදුක්ඛ"
res_word = analyzer.analyze(word_mask_input)
print("Word MLM predictions:")
for i, w in enumerate(res_word["predictions"]["word_completion"], 1):
    print(f"  {i}. {w['token_str']} (Score: {w['score']:.4f})")
# Expected Output: 1. වූ (or similar high-probability vocabulary word)
```

---

### TASK 3: Keyword Extraction & Dictionary Meaning Mapping
**Objective:** Extract keywords and resolve meanings, falling back to Word2Vec cosine similarity if OOV.

```python
from sinhala_nlp.pipeline import SinhalaNLPAnalyzer

analyzer = SinhalaNLPAnalyzer()
analyzer.initialize()

# Test Case (Includes OOV words like 'පරදුක්ඛ' which will fallback)
text = "පරදුක්ඛ දුක්ඛිතවූ කරුණානිධාන වූ මෛත්‍රී සිද්ධිය"
res = analyzer.analyze(text)

print("Keyword meanings:")
for entry in res["extracted_keywords"]:
    print(f"Word: '{entry['keyword']}'")
    print(f"  Lemma:      '{entry['lemma']}'")
    print(f"  Match Type: '{entry['match_type']}'")
    print(f"  Meaning:    '{entry['definition'][:80]}...'")
    if "w2v_similarity" in entry:
         print(f"  Similarity: {entry['w2v_similarity']:.4f}")
```

---

### TASK 4: Morpho-Syntactic Tagging
**Objective:** Categorize nouns and verbs with POS tags and morphological suffix attributes.

```python
from sinhala_nlp.pipeline import SinhalaNLPAnalyzer

analyzer = SinhalaNLPAnalyzer()
analyzer.initialize()

# Test Case
text = "රජු නුවරට ගියේය"
res = analyzer.analyze(text)

print("Morphological features:")
for entry in res["morpho_tags"]:
    print(f"Word: '{entry['token']}'")
    print(f"  POS Tag:   {entry['pos']}")
    print(f"  Lemma:     {entry.get('lemma', '')}")
    if entry['pos'] == 'noun':
        print(f"  Semantic:  {entry.get('semantic_type', '')}")
        print(f"  Suffixes:  {entry.get('suffix_features', {})}")
    elif entry['pos'] == 'verb':
        print(f"  Tense:     {entry.get('tense', '')}")
        print(f"  Voice:     {entry.get('voice', '')}")
        print(f"  Suffixes:  {entry.get('suffix_features', {})}")
```

---

## 4. End-to-End Inference Demo
You can run a complete analyze call as follows:

```python
from sinhala_nlp.pipeline import SinhalaNLPAnalyzer

# Initialize unified pipeline
analyzer = SinhalaNLPAnalyzer()
analyzer.initialize()

# Query text with a word mask [MASK]
query = "ශාක්‍ය [MASK] තිලකවූ පරදුක්ඛ දුක්ඛිතවූ මෛත්‍රී සිද්ධිය"

# Run end-to-end analyzer
output = analyzer.analyze(query)

# View results in formatted JSON
import json
print(json.dumps(output, ensure_ascii=False, indent=2))
```
