"""Project-wide paths and constants for the Sinhala NLP pipeline."""

from pathlib import Path

# Repository root (parent of sinhala_nlp package)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TRIE_PATH = OUTPUT_DIR / "sinhala_dictionary.trie.pkl"
SYNTHETIC_DATA_DIR = OUTPUT_DIR / "synthetic_segmentation"
MODELS_DIR = OUTPUT_DIR / "models"
SEGMENTER_DIR = MODELS_DIR / "char_bilstm_crf"
CHAR_LM_DIR = MODELS_DIR / "char_lm"
MORPH_TAGGER_DIR = MODELS_DIR / "morph_tagger"

# Model hyperparameters (defaults for research-scale runs)
SEG_MAX_LEN = 256
SEG_EMBED_DIM = 64
SEG_HIDDEN_DIM = 128
SEG_NUM_LAYERS = 2
SEG_DROPOUT = 0.3
CHAR_LM_EMBED_DIM = 64
CHAR_LM_HIDDEN_DIM = 128
CHAR_LM_NUM_LAYERS = 1

# Input datasets
JATHAKA_CORPUS = DATA_DIR / "Jathaka-Katha-Potha_Pandukabhaya.txt"
SWABASHA_CORPUS = DATA_DIR / "swa_bhasha_word.txt"
DICTIONARY_CSV = DATA_DIR / "sinhala_dictionary.csv"

# Sinhala Unicode block
SINHALA_CHAR_START = 0x0D80
SINHALA_CHAR_END = 0x0DFF

# BMES boundary tags for character-level sequence labeling
BMES_TAGS = ("B", "M", "E", "S")
BMES_TAG2ID = {tag: idx for idx, tag in enumerate(BMES_TAGS)}
BMES_ID2TAG = {idx: tag for tag, idx in BMES_TAG2ID.items()}

# POS abbreviations observed in the Sinhala dictionary glosses
POS_PATTERNS = {
    "නා.": "noun",
    "නා.ප්‍ර.": "proper_noun",
    "නා.බහු.": "noun_plural",
    "වි.": "adjective",
    "ක්‍රි.": "verb",
    "ක්‍රි.ප්‍ර.": "verb",
    "ක්‍රියා.": "verb",
    "නි.": "adverb",
    "අව.": "indeclinable",
    "අව්‍ය.": "indeclinable",
    "ප්‍ර.": "prefix",
    "නි.ප්‍ර.": "prefix",
    "උ.": "suffix",
}
