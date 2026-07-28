"""
Suffix-rule assisted morphological tagger for Sinhala nouns and verbs.

Combines deterministic inflection heuristics with optional dictionary POS
lookups for lemma resolution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sinhala_nlp.preprocessing.trie import SinhalaTrie

# --- Noun suffix patterns (case / postposition markers) ---
NOUN_SUFFIX_RULES: list[tuple[str, str]] = [
    ("ගේ", "genitive"),
    ("ට", "dative"),
    ("න්", "instrumental_ablative"),
    ("ව", "accusative"),
    ("ද", "emphatic"),
    ("ම", "emphatic_inclusive"),
    ("ය", "vocative"),
    ("වල", "locative_plural"),
    ("වලට", "dative_plural"),
    ("යන්", "plural"),
    ("වර", "instance"),
]

# --- Verb inflection suffixes ---
VERB_SUFFIX_RULES: list[tuple[str, dict[str, str]]] = [
    ("මින්", {"aspect": "simultaneous", "form": "participial"}),
    ("ලා", {"tense": "past", "voice": "active"}),
    ("යි", {"tense": "present", "mood": "definite"}),
    ("නවා", {"aspect": "continuative"}),
    ("මු", {"tense": "future", "person": "1pl"}),
    ("මි", {"tense": "present", "person": "1sg"}),
    ("ව", {"voice": "passive"}),
    ("න්න", {"form": "infinitive"}),
    ("න්නේ", {"tense": "present", "form": "participial"}),
    ("න්නට", {"form": "infinitive_dative"}),
]

# Named entity / semantic noun heuristics (classical + modern patterns)
PROPER_NOUN_MARKERS = re.compile(
    r"(රජ|නුවර|ගම|වහන්සේ|බුදු|දෙව|මහ|ශ්‍රී|ජා|කුල|වංශ)"
)
ORG_MARKERS = re.compile(r"(සංඝ|මණ්ඩල|සociety|ආයතන|මහල|ආරාම)")
LOCATION_MARKERS = re.compile(r"(නුවර|ගම|දිව|නග|තෙර|ගiri|ප්‍රදේශ|භුමි)")
PERSON_MARKERS = re.compile(r"(රජ|තාපස|භික්|මහණ|පුරුෂ|අමාත්|බමුණ)")
ARTEFACT_MARKERS = re.compile(r"(පො|සඟ|රථ|අශ|ධන|විහා|නිග|බෝ|මු|ආසන)")
ABSTRACT_MARKERS = re.compile(r"(ධර්|නිව|කල්|පිණ|කරු|සත|පාර|භව|ආත්)")


@dataclass
class NounTag:
    token: str
    lemma: str = ""
    category: str = "common_noun"
    semantic_type: str = "common"
    suffix_features: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "pos": "noun",
            "token": self.token,
            "lemma": self.lemma or self.token,
            "category": self.category,
            "semantic_type": self.semantic_type,
            "suffix_features": self.suffix_features,
        }


@dataclass
class VerbTag:
    token: str
    lemma: str = ""
    tense: str = "unknown"
    voice: str = "active"
    mood: str = "unknown"
    aspect: str = "unknown"
    form: str = "finite"
    suffix_features: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "pos": "verb",
            "token": self.token,
            "lemma": self.lemma or self.token,
            "tense": self.tense,
            "voice": self.voice,
            "mood": self.mood,
            "aspect": self.aspect,
            "form": self.form,
            "suffix_features": self.suffix_features,
        }


class MorphologicalTagger:
    """
    Rule-based morphological analyzer with dictionary-backed lemma lookup.

    Pipeline per token:
      1. Dictionary POS lookup (if trie available)
      2. Suffix stripping and feature assignment
      3. Semantic noun subtype classification via pattern rules
    """

    def __init__(self, trie: SinhalaTrie | None = None) -> None:
        self.trie = trie

    def analyze_tokens(self, tokens: list[str], pos_tags: list[str] | None = None) -> list[dict]:
        if pos_tags is not None:
            if len(pos_tags) != len(tokens):
                pos_tags = pos_tags[:len(tokens)] + ["unknown"] * max(0, len(tokens) - len(pos_tags))
            return [self.analyze_token(tok, tag) for tok, tag in zip(tokens, pos_tags)]
        return [self.analyze_token(tok) for tok in tokens]

    def analyze_token(self, token: str, pos_tag: str | None = None) -> dict:
        dict_pos = self._dictionary_pos(token)
        # Use predicted POS tag if dictionary pos is unknown
        resolved_pos = dict_pos or pos_tag

        if resolved_pos == "verb" or self._looks_like_verb(token):
            return self._tag_verb(token).to_dict()

        if resolved_pos in ("noun", "proper_noun", "noun_plural") or self._looks_like_noun(token):
            return self._tag_noun(token, dict_pos=resolved_pos).to_dict()

        return {
            "pos": resolved_pos or "unknown",
            "token": token,
            "lemma": self._lookup_lemma(token) or token,
        }

    def _dictionary_pos(self, token: str) -> str | None:
        if not self.trie:
            return None
        entries = self.trie.search_exact(token)
        if entries:
            return entries[0].pos_type
        return None

    def _lookup_lemma(self, token: str) -> str | None:
        if not self.trie:
            return None
        entries = self.trie.search_exact(token)
        return entries[0].lemma if entries else None

    def _strip_suffix(
        self, token: str, suffixes: list[tuple[str, str]]
    ) -> tuple[str, dict[str, str]]:
        for suffix, feature in sorted(suffixes, key=lambda x: len(x[0]), reverse=True):
            if token.endswith(suffix) and len(token) > len(suffix):
                return token[: -len(suffix)], {feature: suffix}
        return token, {}

    def _looks_like_verb(self, token: str) -> bool:
        for suffix, _ in VERB_SUFFIX_RULES:
            if token.endswith(suffix):
                return True
        return False

    def _looks_like_noun(self, token: str) -> bool:
        for suffix, _ in NOUN_SUFFIX_RULES:
            if token.endswith(suffix):
                return True
        return bool(PROPER_NOUN_MARKERS.search(token))

    def _tag_verb(self, token: str) -> VerbTag:
        lemma = token
        features: dict[str, str] = {}
        tense = "unknown"
        voice = "active"
        mood = "unknown"
        aspect = "unknown"
        form = "finite"

        for suffix, attrs in sorted(VERB_SUFFIX_RULES, key=lambda x: len(x[0]), reverse=True):
            if token.endswith(suffix) and len(token) > len(suffix):
                lemma = token[: -len(suffix)]
                features = {k: v for k, v in attrs.items()}
                tense = attrs.get("tense", tense)
                voice = attrs.get("voice", voice)
                mood = attrs.get("mood", mood)
                aspect = attrs.get("aspect", aspect)
                form = attrs.get("form", form)
                break

        dict_lemma = self._lookup_lemma(token) or self._lookup_lemma(lemma)
        return VerbTag(
            token=token,
            lemma=dict_lemma or lemma,
            tense=tense,
            voice=voice,
            mood=mood,
            aspect=aspect,
            form=form,
            suffix_features=features,
        )

    def _tag_noun(self, token: str, dict_pos: str | None = None) -> NounTag:
        stem, suffix_feats = self._strip_suffix(
            token, [(s, f) for s, f in NOUN_SUFFIX_RULES]
        )
        lemma = self._lookup_lemma(token) or self._lookup_lemma(stem) or stem

        category = "proper_noun" if dict_pos == "proper_noun" else "common_noun"
        semantic = self._noun_semantic_type(token, lemma)

        if dict_pos == "proper_noun":
            semantic = "person" if semantic == "common" else semantic

        return NounTag(
            token=token,
            lemma=lemma,
            category=category,
            semantic_type=semantic,
            suffix_features=suffix_feats,
        )

    def _noun_semantic_type(self, token: str, lemma: str) -> str:
        text = token + lemma
        if PERSON_MARKERS.search(text) or PROPER_NOUN_MARKERS.search(text):
            return "person"
        if LOCATION_MARKERS.search(text):
            return "location"
        if ORG_MARKERS.search(text):
            return "organization"
        if ARTEFACT_MARKERS.search(text):
            return "artefact"
        if ABSTRACT_MARKERS.search(text):
            return "abstract"
        return "common"
