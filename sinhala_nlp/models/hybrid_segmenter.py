"""
Hybrid segmenter: Trie dictionary lookup + BiLSTM-CRF neural model.

The trie provides deterministic word-boundary priors for in-vocabulary
spans; the neural tagger handles OOV sandhi and morphological fusions.
"""

from __future__ import annotations

from dataclasses import dataclass

from sinhala_nlp.models.char_bilstm_crf import CharBiLSTMCRF
from sinhala_nlp.models.char_vocab import CharVocabulary
from sinhala_nlp.preprocessing.synthetic_data import bmes_to_tokens, tokens_to_bmes
from sinhala_nlp.preprocessing.trie import SinhalaTrie


@dataclass
class HybridSegmentationResult:
    tokens: list[str]
    bmes_tags: list[str]
    trie_hits: int
    neural_only: int


class HybridSegmenter:
    """
    Merge trie longest-prefix boundaries with neural BMES predictions.

    Strategy:
      1. Run neural BMES decode.
      2. Run trie greedy segmentation → convert to BMES.
      3. Where trie marks a dictionary word (entries non-empty), override
         neural tags for that span with trie-derived BMES.
    """

    def __init__(
        self,
        trie: SinhalaTrie,
        model: CharBiLSTMCRF,
        vocab: CharVocabulary,
        *,
        prefer_trie_on_dict_hit: bool = True,
    ) -> None:
        self.trie = trie
        self.model = model
        self.vocab = vocab
        self.prefer_trie_on_dict_hit = prefer_trie_on_dict_hit

    def segment(self, unspaced: str) -> HybridSegmentationResult:
        neural_tags = self.model.predict_tags(unspaced, self.vocab)
        merged = list(neural_tags)
        trie_hits = 0
        neural_only = 0

        if self.prefer_trie_on_dict_hit:
            trie_tags = self._trie_to_bmes(unspaced)
            if len(trie_tags) == len(unspaced):
                pos = 0
                for token, entries in self.trie.segment_greedy(unspaced):
                    span = len(token)
                    if entries:
                        trie_hits += 1
                        merged[pos : pos + span] = trie_tags[pos : pos + span]
                    else:
                        neural_only += 1
                    pos += span

        tokens = bmes_to_tokens(unspaced, merged)
        return HybridSegmentationResult(
            tokens=tokens,
            bmes_tags=merged,
            trie_hits=trie_hits,
            neural_only=neural_only,
        )

    def _trie_to_bmes(self, unspaced: str) -> list[str]:
        tokens = [tok for tok, _ in self.trie.segment_greedy(unspaced)]
        _, bmes = tokens_to_bmes(tokens)
        return bmes
