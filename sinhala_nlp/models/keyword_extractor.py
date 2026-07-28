"""
Keyword Extraction and Dictionary Mapping fallback.
Uses TF-IDF for term salience scoring and Word2Vec word embeddings
for mapping out-of-vocabulary keywords to close dictionary synonyms.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from typing import Any

from sinhala_nlp.preprocessing.normalization import tokenize_spaced_text
from sinhala_nlp.preprocessing.trie import SinhalaTrie, DictionaryEntry

class SinhalaKeywordExtractor:
    """Extracts salient keywords from Sinhala text using TF-IDF."""

    def __init__(self) -> None:
        self.vectorizer = None
        self.feature_names = []
        self.vocab = {}
        self.idf = []

    def train(self, documents: list[str]) -> None:
        """Train TF-IDF statistics on corpus sentences."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        print(f"Training TF-IDF on {len(documents)} documents...")
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize_spaced_text,
            token_pattern=None,
            max_df=0.9,
            min_df=2
        )
        self.vectorizer.fit(documents)
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.vocab = self.vectorizer.vocabulary_
        self.idf = self.vectorizer.idf_
        print(f"✓ TF-IDF trained with vocabulary size {len(self.feature_names):,}")

    def extract_keywords(self, text: str, top_n: int = 5) -> list[tuple[str, float]]:
        """Extract top-N keywords from text with their TF-IDF scores."""
        tokens = tokenize_spaced_text(text)
        if not tokens:
            return []

        if self.vectorizer is None:
            # Fallback to simple word counts if not trained
            from collections import Counter
            counts = Counter(tokens)
            total = len(tokens)
            return [(tok, float(cnt / total)) for tok, cnt in counts.most_common(top_n)]

        try:
            tfidf_matrix = self.vectorizer.transform([text])
            feature_index = tfidf_matrix.nonzero()[1]
            tfidf_scores = zip(feature_index, tfidf_matrix.data)
            
            scored_terms = []
            for idx, score in tfidf_scores:
                scored_terms.append((self.feature_names[idx], float(score)))
                
            scored_terms.sort(key=lambda x: x[1], reverse=True)
            
            # If no terms have non-zero TF-IDF, fall back to simple frequency
            if not scored_terms:
                from collections import Counter
                counts = Counter(tokens)
                total = len(tokens)
                return [(tok, float(cnt / total)) for tok, cnt in counts.most_common(top_n)]

            return scored_terms[:top_n]
        except Exception as e:
            print(f"Error during TF-IDF keyword extraction: {e}")
            from collections import Counter
            counts = Counter(tokens)
            return [(tok, float(cnt / len(tokens))) for tok, cnt in counts.most_common(top_n)]


class WordEmbeddingFallback:
    """Uses Word2Vec embeddings to resolve definitions for out-of-vocabulary lemmas."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.model = None
        self.is_loaded = False

    def train_word2vec(self, sentences: list[list[str]], output_path: Path | str) -> None:
        """Train a Word2Vec model on pre-tokenized sentences."""
        from gensim.models import Word2Vec
        print(f"Training Word2Vec model on {len(sentences)} tokenized sentences...")
        # Self-contained training setup
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=100,
            window=5,
            min_count=2,
            workers=4,
            epochs=5
        )
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(output_path))
        self.model_path = output_path
        self.is_loaded = True
        print(f"✓ Word2Vec model saved → {output_path}")

    def load(self, model_path: Path | str | None = None) -> bool:
        """Load Word2Vec model weights."""
        if model_path:
            self.model_path = Path(model_path)
        if not self.model_path or not self.model_path.exists():
            print(f"Warning: Word2Vec model path '{self.model_path}' does not exist.")
            self.is_loaded = False
            return False

        try:
            from gensim.models import Word2Vec
            print(f"Loading Word2Vec model from {self.model_path}...")
            self.model = Word2Vec.load(str(self.model_path))
            self.is_loaded = True
            print("✓ Word2Vec model loaded successfully.")
            return True
        except Exception as e:
            print(f"Error loading Word2Vec model: {e}")
            self.is_loaded = False
            return False

    def find_fallback_definition(
        self,
        word: str,
        trie: SinhalaTrie,
        top_n: int = 100
    ) -> dict[str, Any] | None:
        """
        Query Word2Vec for terms similar to *word*, and return the
        dictionary entry of the first term that exists in the Trie.
        """
        if not self.is_loaded or self.model is None:
            return None

        # Clean up word
        word = word.strip()
        if not word:
            return None

        # Check if the word is already in the Word2Vec vocabulary
        if word not in self.model.wv:
            # Check for close spelling/substring matches as fallback
            # (e.g. stripping suffixes)
            from difflib import get_close_matches
            vocab_keys = list(self.model.wv.index_to_key)
            matches = get_close_matches(word, vocab_keys, n=1, cutoff=0.7)
            if matches:
                word = matches[0]
            else:
                return None

        try:
            # Retrieve similar words from Word2Vec
            similar_words = self.model.wv.most_similar(word, topn=top_n)
            
            for sim_word, score in similar_words:
                # Retrieve the exact entries from the dictionary Trie
                entries = trie.search_exact(sim_word)
                if entries:
                    entry = entries[0]
                    return {
                        "lemma": entry.lemma,
                        "definition": entry.definition,
                        "pos_type": entry.pos_type,
                        "similarity": float(score),
                        "synonym": sim_word
                    }
            return None
        except Exception as e:
            print(f"Error during embedding similarity lookup: {e}")
            return None

    def complete_prefix(self, prefix: str, limit: int = 20) -> list[str]:
        """Return corpus vocabulary words that begin with *prefix*."""
        if not self.is_loaded or self.model is None or not prefix:
            return []

        matches = [
            word
            for word in self.model.wv.index_to_key
            if word.startswith(prefix) and len(word) > len(prefix)
        ]
        matches.sort(key=lambda word: (-self.model.wv.get_vecattr(word, "count"), word))
        return matches[:limit]

    def related_words(self, word: str, limit: int = 10) -> list[tuple[str, float]]:
        """Return semantically related in-vocabulary words with similarity scores."""
        if not self.is_loaded or self.model is None or word not in self.model.wv:
            return []

        return [
            (candidate, float(score))
            for candidate, score in self.model.wv.most_similar(word, topn=limit)
        ]
