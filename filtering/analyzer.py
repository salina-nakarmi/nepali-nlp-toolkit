"""
Frequency analysis utilities for Nepali and English text.

Useful as a preprocessing step for:
  - Keyword extraction
  - Building vocabulary for MT / ASR systems
  - Corpus statistics
"""

from collections import Counter
from typing import List, Dict, Tuple, Optional
import math

from .tokenizer import word_tokenize, sentence_tokenize
from .stopwords import remove_stopwords
from .detector import detect_language


class FrequencyAnalyzer:
    """
    Analyze word and character frequency in Nepali/English text.

    Example usage:
        analyzer = FrequencyAnalyzer()
        analyzer.fit("नेपाल एक सुन्दर देश हो। नेपालको राजधानी काठमाडौं हो।")
        print(analyzer.top_words(5))
        print(analyzer.statistics())
    """

    def __init__(self, remove_stops: bool = True, language: str = "auto"):
        """
        Args:
            remove_stops: Whether to remove stopwords before analysis
            language: 'nepali', 'english', 'both', or 'auto' (auto-detect)
        """
        self.remove_stops = remove_stops
        self.language = language
        self._word_freq: Counter = Counter()
        self._char_freq: Counter = Counter()
        self._sentences: List[str] = []
        self._tokens: List[str] = []
        self._raw_text: str = ""
        self._detected_lang: str = "unknown"

    def fit(self, text: str) -> "FrequencyAnalyzer":
        """
        Process text and compute frequency distributions.

        Args:
            text: Raw input text

        Returns:
            self (for chaining)
        """
        self._raw_text = text
        detection = detect_language(text)
        self._detected_lang = detection["language"]

        lang = self._detected_lang if self.language == "auto" else self.language
        if lang == "mixed":
            lang = "both"
        elif lang == "unknown":
            lang = "nepali"  # default

        self._sentences = sentence_tokenize(text)
        tokens = word_tokenize(text, lowercase=(lang == "english"))

        if self.remove_stops:
            tokens = remove_stopwords(tokens, language=lang)

        self._tokens = tokens
        self._word_freq = Counter(tokens)
        self._char_freq = Counter(ch for ch in text if ch.strip() and ch not in "।॥.,!?;:'\"")

        return self

    def top_words(self, n: int = 10) -> List[Tuple[str, int]]:
        """Return the top-n most frequent words."""
        return self._word_freq.most_common(n)

    def top_chars(self, n: int = 10) -> List[Tuple[str, int]]:
        """Return the top-n most frequent characters."""
        return self._char_freq.most_common(n)

    def vocabulary(self) -> set:
        """Return the full vocabulary (unique word types)."""
        return set(self._word_freq.keys())

    def statistics(self) -> Dict:
        """
        Return a summary of corpus statistics.

        Returns dict with:
          - detected_language
          - num_sentences
          - num_tokens
          - vocabulary_size
          - type_token_ratio (lexical diversity)
          - avg_sentence_length (in tokens)
          - most_common_word
        """
        num_tokens = len(self._tokens)
        vocab_size = len(self.vocabulary())
        ttr = round(vocab_size / num_tokens, 4) if num_tokens > 0 else 0.0
        avg_sent_len = (
            round(num_tokens / len(self._sentences), 2) if self._sentences else 0.0
        )
        top = self._word_freq.most_common(1)

        return {
            "detected_language": self._detected_lang,
            "num_sentences": len(self._sentences),
            "num_tokens": num_tokens,
            "vocabulary_size": vocab_size,
            "type_token_ratio": ttr,
            "avg_sentence_length_tokens": avg_sent_len,
            "most_common_word": top[0] if top else None,
        }

    def term_frequency(self, word: str) -> float:
        """Return the normalized term frequency of a word."""
        total = sum(self._word_freq.values())
        return self._word_freq[word] / total if total > 0 else 0.0

    def __repr__(self):
        return (
            f"FrequencyAnalyzer(tokens={len(self._tokens)}, "
            f"vocab={len(self.vocabulary())}, "
            f"lang={self._detected_lang})"
        )