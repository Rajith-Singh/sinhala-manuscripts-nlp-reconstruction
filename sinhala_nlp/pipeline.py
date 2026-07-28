"""
Unified Sinhala NLP Inference Pipeline.
Coordinates all modules: segmentation, language modeling, keyword mapping,
POS sequence tagging, and morphological analysis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from sinhala_nlp.config import (
    CHAR_LM_DIR,
    SEGMENTER_DIR,
    TRIE_PATH,
    PROJECT_ROOT
)
from sinhala_nlp.preprocessing.normalization import normalize_sinhala_text, unspace_tokens
from sinhala_nlp.preprocessing.trie import SinhalaTrie
from sinhala_nlp.models.char_bilstm_crf import CharBiLSTMCRF
from sinhala_nlp.models.char_lm import CharLanguageModel
from sinhala_nlp.models.hybrid_segmenter import HybridSegmenter
from sinhala_nlp.models.word_mlm import SinhalaWordMLM
from sinhala_nlp.models.pos_tagger import POSSequenceTagger
from sinhala_nlp.models.morph_tagger import MorphologicalTagger
from sinhala_nlp.models.keyword_extractor import SinhalaKeywordExtractor, WordEmbeddingFallback
from sinhala_nlp.models.llm_refiner import LLMRefiner


class SinhalaNLPAnalyzer:
    """
    End-to-end Sinhala NLP pipeline.
    Accepts raw unspaced (or regular) strings and returns structured JSON analysis.
    """

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        
        # Paths
        self.trie_path = TRIE_PATH
        self.segmenter_path = SEGMENTER_DIR / "segmenter.pt"
        self.char_lm_path = CHAR_LM_DIR / "char_lm.pt"
        self.pos_tagger_path = PROJECT_ROOT / "outputs" / "models" / "pos_tagger" / "pos_tagger.pt"
        self.word2vec_path = PROJECT_ROOT / "outputs" / "models" / "word2vec.model"
        
        # Modules
        self.trie = None
        self.segmenter = None
        self.char_lm = None
        self.word_mlm = None
        self.pos_tagger = None
        self.morph_tagger = None
        self.keyword_extractor = None
        self.embedding_fallback = None
        self.llm_refiner = None
        
        # Vocabularies
        self.char_vocab = None
        self.pos_word_vocab = None
        
        self.is_initialized = False

        # Real-time correction/diagnostics support (built once in initialize()).
        self._known_vocab: set[str] = set()
        self._correction_buckets: dict[tuple[int, str], list[str]] = {}
        self._correction_length_buckets: dict[int, list[str]] = {}
        self._diagnostic_cache: dict[str, dict[str, Any]] = {}

    def initialize(self) -> None:
        """Load all model checkpoints and metadata."""
        print("Initializing SinhalaNLPAnalyzer pipeline...")
        
        # 1. Load Dictionary Trie
        if self.trie_path.exists():
            self.trie = SinhalaTrie.load(self.trie_path)
            print("  Trie loaded.")
        else:
            print("  Warning: Trie dictionary not found. Using empty Trie.")
            self.trie = SinhalaTrie()

        # 2. Load Neural Segmenter & Char Vocab
        if self.segmenter_path.exists():
            seg_model, self.char_vocab = CharBiLSTMCRF.load_checkpoint(self.segmenter_path, self.device)
            self.segmenter = HybridSegmenter(self.trie, seg_model, self.char_vocab)
            print("  Neural segmenter loaded.")
        else:
            print("  Warning: Segmenter checkpoint not found. Using greedy Trie segmenter.")
            self.segmenter = HybridSegmenter(self.trie, None, None, prefer_trie_on_dict_hit=True)

        # 3. Load Character Language Model
        if self.char_lm_path.exists():
            self.char_lm, _ = CharLanguageModel.load_checkpoint(self.char_lm_path, self.device)
            print("  Character LM loaded.")
        else:
            print("  Warning: Character LM checkpoint not found. Infilling will run in fallback mode.")

        # 4. Load Word-Level MLM
        self.word_mlm = SinhalaWordMLM(device=str(self.device))
        self.word_mlm.load()

        # 5. Load POS Sequence Tagger
        if self.pos_tagger_path.exists():
            self.pos_tagger, self.pos_word_vocab = POSSequenceTagger.load_checkpoint(
                self.pos_tagger_path, self.device
            )
            print("  POS sequence tagger loaded.")
        else:
            print("  Warning: POS tagger checkpoint not found. Morphological tagger will fall back to rules.")

        # 6. Initialize Morphological Tagger
        self.morph_tagger = MorphologicalTagger(self.trie)

        # 7. Initialize Keyword Extractor & Word2Vec
        extractor_pkl = PROJECT_ROOT / "outputs" / "models" / "keyword_extractor.pkl"
        if extractor_pkl.exists():
            import pickle
            try:
                with open(extractor_pkl, "rb") as handle:
                    self.keyword_extractor = pickle.load(handle)
                print("  TF-IDF Keyword Extractor loaded.")
            except Exception as e:
                print(f"  Warning: Failed to load pre-trained TF-IDF: {e}. Reinitializing.")
                self.keyword_extractor = SinhalaKeywordExtractor()
        else:
            self.keyword_extractor = SinhalaKeywordExtractor()
            
        self.embedding_fallback = WordEmbeddingFallback(self.word2vec_path)
        self.embedding_fallback.load()
        self._build_correction_index()

        # 8. Optional LLM refinement layer (disabled unless SINHALA_LLM_PROVIDER is set).
        # Construction only reads env vars — no network calls happen here.
        self.llm_refiner = LLMRefiner()
        if self.llm_refiner.is_enabled:
            print(f"  LLM refinement enabled (provider={self.llm_refiner.provider}, model={self.llm_refiner.model}).")
        else:
            print("  LLM refinement disabled (set SINHALA_LLM_PROVIDER=openai and OPENAI_API_KEY to enable).")

        self.is_initialized = True
        print("✓ SinhalaNLPAnalyzer pipeline initialization complete.")

    def _segment_text(
        self,
        clean_text_for_seg: str,
        unspaced_input: list[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """
        Shared word-segmentation logic used by both `analyze()` (full batch
        analysis) and `predict_realtime()` (low-latency per-keystroke calls).
        Returns (tokens, bmes_tags).
        """
        if unspaced_input is None:
            unspaced_input = unspace_tokens(clean_text_for_seg.split())

        if self.segmenter and self.char_vocab:
            if " " not in clean_text_for_seg or len(clean_text_for_seg.split()) <= 1:
                seg_result = self.segmenter.segment(unspaced_input)
                return seg_result.tokens, seg_result.bmes_tags
            return clean_text_for_seg.split(), []

        trie_segments = self.trie.segment_greedy(unspaced_input)
        return [tok for tok, _ in trie_segments], []

    def _build_correction_index(self) -> None:
        """
        Build an in-memory lookup used for real-time typo detection.

        Combines dictionary lemmas (classical vocabulary) with the corpus
        Word2Vec vocabulary (modern/common word forms) into one known
        vocabulary set. Candidates are double-indexed — by (length, first
        character) for a tight, near-instant lookup (typos rarely change the
        first letter), and by length alone as a bounded fallback for the
        rarer first-letter typo — so correction lookups never have to scan
        the whole vocabulary on a keystroke.
        """
        from collections import defaultdict

        by_length_and_first: dict[tuple[int, str], list[str]] = defaultdict(list)
        by_length: dict[int, list[str]] = defaultdict(list)
        known: set[str] = set()

        def register(word: str) -> None:
            if not word or word in known:
                return
            known.add(word)
            by_length_and_first[(len(word), word[0])].append(word)
            by_length[len(word)].append(word)

        for lemma in self.trie.iter_lemmas():
            register(lemma)

        if self.embedding_fallback and self.embedding_fallback.is_loaded:
            for word in self.embedding_fallback.model.wv.index_to_key:
                register(word)

        self._known_vocab = known
        self._correction_buckets = dict(by_length_and_first)
        self._correction_length_buckets = dict(by_length)
        self._diagnostic_cache = {}

    def _is_known_word(self, word: str) -> bool:
        """True if *word* is an exact dictionary lemma or in the corpus vocabulary."""
        return bool(word) and (word in self._known_vocab or bool(self.trie.search_exact(word)))

    def _suggest_correction(self, token: str) -> str | None:
        """Find a likely-intended known word for a possibly mistyped token."""
        from difflib import get_close_matches

        first_char = token[0]
        candidates: list[str] = []
        for length in (len(token) - 1, len(token), len(token) + 1):
            candidates.extend(self._correction_buckets.get((length, first_char), []))

        if len(candidates) < 5:
            # Rare case: the first letter itself may be the typo. Fall back to
            # length-only buckets, capped so worst-case cost stays bounded.
            for length in (len(token) - 1, len(token), len(token) + 1):
                candidates.extend(self._correction_length_buckets.get(length, [])[:2000])

        if not candidates:
            return None
        matches = get_close_matches(token, candidates, n=1, cutoff=0.72)
        return matches[0] if matches else None

    def _diagnose_token(self, token: str) -> dict[str, Any]:
        """Classify a settled token as known, a likely typo, or unrecognized."""
        if token in self._diagnostic_cache:
            return self._diagnostic_cache[token]

        if len(token) < 3:
            # 1-2 character fragments are too ambiguous to flag as typos —
            # they are usually leftovers of imperfect segmentation while the
            # user is still mid-word, not genuine spelling mistakes.
            status = "known" if self._is_known_word(token) else "short"
            result = {"token": token, "status": status, "suggestion": None}
        elif self._is_known_word(token):
            result = {"token": token, "status": "known", "suggestion": None}
        else:
            suggestion = self._suggest_correction(token)
            result = {
                "token": token,
                "status": "corrected" if suggestion else "unknown",
                "suggestion": suggestion,
            }

        self._diagnostic_cache[token] = result
        return result

    def _build_token_diagnostics(
        self, tokens: list[str], active_prefix: str
    ) -> list[dict[str, Any]]:
        """
        Per-token status used to color-code the live editor: the trailing
        in-progress word is marked "typing" (still incomplete); settled
        tokens are checked against the known vocabulary and, when unknown,
        matched against the closest known word as a correction suggestion.
        """
        diagnostics: list[dict[str, Any]] = []
        for idx, token in enumerate(tokens):
            if idx == len(tokens) - 1 and active_prefix and token == active_prefix:
                diagnostics.append({"token": token, "status": "typing", "suggestion": None})
            else:
                diagnostics.append(self._diagnose_token(token))
        return diagnostics

    def _merge_typo_fragments(self, tokens: list[str]) -> list[str]:
        """
        Rejoin runs that greedy/neural segmentation broke into tiny valid
        dictionary fragments but which together look like one misspelled
        word. This prevents a typo such as a missing final character from
        being silently displayed as a sequence of unrelated one-character
        "known" words, and gives the correction layer a single clickable
        target.
        """
        merged: list[str] = []
        index = 0
        while index < len(tokens):
            best: tuple[int, str] | None = None
            candidate = tokens[index]
            # A correction needs enough context to be meaningful. Looking at
            # up to five adjacent fragments keeps this bounded per keystroke.
            for end in range(index + 1, min(len(tokens), index + 5) + 1):
                if end > index + 1:
                    candidate += tokens[end - 1]
                if not any(len(fragment) < 3 for fragment in tokens[index:end]):
                    continue
                if len(candidate) < 3 or self._is_known_word(candidate):
                    continue
                suggestion = self._suggest_correction(candidate)
                if suggestion:
                    best = (end, candidate)

            if best:
                end, candidate = best
                merged.append(candidate)
                index = end
            else:
                merged.append(tokens[index])
                index += 1
        return merged

    def _active_prefix(self, tokens: list[str]) -> str:
        """
        Return the trailing token if it still looks like an in-progress word.

        Only the final segmented token is considered (not the whole run-on
        buffer), so already-completed words earlier in the text are never
        mistaken for an unfinished prefix — this is what lets a fresh round
        of next-word suggestions appear right after a suggestion is accepted.
        """
        if not tokens:
            return ""
        last = tokens[-1]
        if len(last) >= 2 and self.trie.has_prefix(last) and not self.trie.search_exact(last):
            return last
        return ""

    def _predict_realtime_words(
        self,
        segmented_tokens: list[str],
        active_prefix: str,
        top_k_words: int,
    ) -> list[dict[str, Any]]:
        """
        Rank suggestions based on the current writing state:
          - if the trailing word is still incomplete, offer whole-word
            completions of it only (dictionary + corpus vocabulary);
          - once the trailing word is complete, offer next-word predictions
            (semantically related words, then language-model continuations)
            using the full accepted context — so accepting a suggestion
            immediately refreshes the next round of suggestions.
        """
        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add(word: str, score: float, source: str) -> None:
            word = word.strip()
            if len(word) < 2 or word in seen or " " in word:
                return
            seen.add(word)
            candidates.append({"token_str": word, "score": round(float(score), 4), "source": source})

        if active_prefix:
            for entry in self.trie.prefix_entries(active_prefix, limit=30):
                if entry.lemma.startswith(active_prefix):
                    add(entry.lemma, 1.0, "dictionary_completion")
            if self.embedding_fallback:
                for word in self.embedding_fallback.complete_prefix(active_prefix, limit=30):
                    add(word, 0.95, "corpus_completion")
            return candidates[:top_k_words]

        context_word = next(
            (token for token in reversed(segmented_tokens) if self._is_known_word(token)),
            "",
        )
        if self.embedding_fallback and context_word:
            for word, score in self.embedding_fallback.related_words(context_word, limit=top_k_words * 3):
                add(word, score, "context_related")

        if self.word_mlm and segmented_tokens:
            for prediction in self.word_mlm.predict_masked_words(
                " ".join(segmented_tokens) + " <mask>", top_k=top_k_words * 5
            ):
                word = prediction["token_str"]
                if self._is_known_word(word):
                    add(word, prediction["score"], "language_model")

        return candidates[:top_k_words]

    def predict_realtime(
        self,
        raw_text: str,
        top_k_words: int = 5,
    ) -> dict[str, Any]:
        """
        Low-latency analysis path meant to be called on every keystroke while
        a user types unspaced Sinhala characters (e.g. a live text box),
        similar to predictive text in a word processor.

        Unlike `analyze()`, this method skips keyword extraction,
        morphological tagging, and LLM refinement so it stays cheap enough
        for interactive/real-time use. It re-segments the *entire* buffer on
        every call (not incrementally), so a continuously growing,
        unspaced character stream always yields a fresh, consistent
        segmentation. It returns:
          - the live word segmentation of everything typed so far
          - ranked whole-word completions and context-related next words
          - per-token diagnostics (known / typing / a likely typo with a
            suggested correction / unrecognized) for a spell-check layer

        Args:
            raw_text: Raw unspaced (or partially spaced) Sinhala text typed so far.
            top_k_words: Number of next-word suggestions to return.
        """
        if not self.is_initialized:
            self.initialize()

        norm_text = normalize_sinhala_text(raw_text, collapse_whitespace=False)
        unspaced_input = unspace_tokens(norm_text.split())

        tokens, bmes_tags = self._segment_text(norm_text, unspaced_input)
        tokens = self._merge_typo_fragments(tokens)
        active_prefix = self._active_prefix(tokens)

        next_word_predictions = self._predict_realtime_words(
            tokens,
            active_prefix,
            top_k_words,
        )
        token_diagnostics = self._build_token_diagnostics(tokens, active_prefix)

        return {
            "input_text": raw_text,
            "normalized_text": norm_text,
            "segmented_tokens": tokens,
            "bmes_tags": bmes_tags,
            "next_word_predictions": next_word_predictions,
            "active_prefix": active_prefix,
            "token_diagnostics": token_diagnostics,
        }

    def analyze(
        self,
        raw_text: str,
        top_k_predictions: int = 20,
        use_llm_refine: bool = False,
    ) -> dict[str, Any]:
        """
        Run end-to-end inference on the input string.
        
        Args:
            raw_text: Raw Sinhala string (which may be unspaced, spaced, or contain mask characters).
            top_k_predictions: Number of suggestions for next-token/infill slots.
            use_llm_refine: If True and an LLM provider is configured (see
                sinhala_nlp/models/llm_refiner.py), run an additional
                retrieval-grounded LLM pass and attach it as
                result["llm_refinement"]. Purely additive: on any failure,
                misconfiguration, or low self-reported confidence, the base
                deterministic result returned below is left untouched.
        """
        if not self.is_initialized:
            self.initialize()

        # Check for mask presence in raw text
        has_mask = any(m in raw_text for m in ["▁", "[MASK]", "<mask>", "<MASK>", "<mask >"])
        
        # 1. Text Normalization
        norm_text = normalize_sinhala_text(raw_text, collapse_whitespace=False)
        
        # Standardize mask markers specifically for Transformer MLM Tokenizer
        mlm_text = norm_text
        for m in ["[MASK]", "<MASK>", "<mask >", "▁"]:
            mlm_text = mlm_text.replace(m, "<mask>")

        # Cleaned version for segmentation (with masks stripped)
        clean_text_for_seg = norm_text
        for p in ["▁", "[MASK]", "<mask>", "<MASK>", "<mask >"]:
            clean_text_for_seg = clean_text_for_seg.replace(p, "")
            
        unspaced_input = unspace_tokens(clean_text_for_seg.split())

        # 2. Word Segmentation
        tokens, bmes_tags = self._segment_text(clean_text_for_seg, unspaced_input)

        # 3. Part-of-Speech Tagging and Morphological Tagging
        if self.pos_tagger and self.pos_word_vocab:
            predicted_pos = self.pos_tagger.predict_pos(tokens, self.pos_word_vocab)
        else:
            predicted_pos = ["unknown"] * len(tokens)

        morph_tagged = self.morph_tagger.analyze_tokens(tokens, predicted_pos)

        # 4. Keyword Extraction & Dictionary Meaning Mapping
        keywords_raw = self.keyword_extractor.extract_keywords(" ".join(tokens), top_n=top_k_predictions)
        
        keyword_mappings = []
        for kw, score in keywords_raw:
            entries = self.trie.search_exact(kw)
            if entries:
                entry = entries[0]
                keyword_mappings.append({
                    "keyword": kw,
                    "lemma": entry.lemma,
                    "definition": entry.definition,
                    "pos_type": entry.pos_type,
                    "match_type": "exact",
                    "score": float(score)
                })
            else:
                fallback = self.embedding_fallback.find_fallback_definition(kw, self.trie)
                if fallback:
                    keyword_mappings.append({
                        "keyword": kw,
                        "lemma": fallback["lemma"],
                        "definition": fallback["definition"],
                        "pos_type": fallback["pos_type"],
                        "match_type": "vector_fallback",
                        "score": float(score),
                        "w2v_synonym": fallback["synonym"],
                        "w2v_similarity": float(fallback["similarity"])
                    })
                else:
                    keyword_mappings.append({
                        "keyword": kw,
                        "lemma": kw,
                        "definition": "(No definition found, OOV)",
                        "pos_type": "unknown",
                        "match_type": "none",
                        "score": float(score)
                    })

        # 5. Missing Value & Next-Token Generation / Predictions
        predictions = {}
        if has_mask:
            # Character Infilling
            if self.char_lm and self.char_vocab:
                char_infill = self.char_lm.infill_missing(norm_text, self.char_vocab, mask_char="▁")
                predictions["character_infill"] = char_infill
            else:
                predictions["character_infill"] = norm_text.replace("▁", "ම")

            # Word Completion using standard <mask> representation
            if self.word_mlm:
                word_mlm_preds = self.word_mlm.predict_masked_words(mlm_text, top_k=top_k_predictions)
                predictions["word_completion"] = word_mlm_preds
        else:
            # Next-character prediction based on prefix
            if self.char_lm and self.char_vocab and unspaced_input:
                prefix = unspaced_input[-min(8, len(unspaced_input)):]
                next_chars = self.char_lm.predict_next_char(prefix, self.char_vocab, top_k=top_k_predictions)
                predictions["next_character"] = [{"char": ch, "probability": prob} for ch, prob in next_chars]
                
            # Next-word prediction (appends <mask> cleanly to sequence end)
            if self.word_mlm:
                predictions["next_word"] = self.word_mlm.predict_masked_words(norm_text.strip() + " <mask>", top_k=top_k_predictions)

        result = {
            "input_text": raw_text,
            "normalized_text": norm_text,
            "segmented_tokens": tokens,
            "bmes_tags": bmes_tags,
            "morpho_tags": morph_tagged,
            "extracted_keywords": keyword_mappings,
            "predictions": predictions
        }

        # 6. Optional retrieval-grounded LLM refinement (opt-in, additive only).
        if use_llm_refine and self.llm_refiner is not None:
            refinement = self.llm_refiner.refine(raw_text, result)
            if refinement is not None:
                result["llm_refinement"] = refinement

        return result