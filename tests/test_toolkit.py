"""
Unit tests for the Nepali NLP Toolkit.
Run with: python -m pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from nepali_nlp.detector import detect_language, is_nepali
from nepali_nlp.tokenizer import word_tokenize, sentence_tokenize, char_ngrams, word_ngrams
from nepali_nlp.stopwords import remove_stopwords, NEPALI_STOPWORDS
from nepali_nlp.analyzer import FrequencyAnalyzer


# ── Detector tests ────────────────────────────────────────────────────────────

class TestDetector:
    def test_nepali_text(self):
        result = detect_language("नमस्ते, मेरो नाम राम हो।")
        assert result["language"] == "nepali"
        assert result["confidence"] > 0.8

    def test_english_text(self):
        result = detect_language("Hello, my name is Ram.")
        assert result["language"] == "english"
        assert result["confidence"] > 0.8

    def test_mixed_text(self):
        result = detect_language("Hello नमस्ते world दुनिया")
        assert result["language"] == "mixed"

    def test_empty_text(self):
        result = detect_language("")
        assert result["language"] == "unknown"

    def test_is_nepali_true(self):
        assert is_nepali("नेपाल एक सुन्दर देश हो।") is True

    def test_is_nepali_false(self):
        assert is_nepali("This is English text.") is False

    def test_devanagari_ratio(self):
        result = detect_language("नेपाली")
        assert result["script_ratio"]["devanagari"] > 0.9


# ── Tokenizer tests ───────────────────────────────────────────────────────────

class TestTokenizer:
    def test_nepali_word_tokenize(self):
        tokens = word_tokenize("नमस्ते, मेरो नाम राम हो।")
        assert "नमस्ते" in tokens
        assert "राम" in tokens
        assert "।" not in tokens  # danda should be stripped

    def test_english_word_tokenize(self):
        tokens = word_tokenize("Hello, my name is Ram.")
        assert "Hello" in tokens
        assert "Ram" in tokens
        assert "." not in tokens

    def test_sentence_tokenize_nepali(self):
        sents = sentence_tokenize("राम स्कूल जान्छ। सीता घर बस्छिन्।")
        assert len(sents) == 2
        assert "राम स्कूल जान्छ" in sents

    def test_sentence_tokenize_english(self):
        sents = sentence_tokenize("Ram goes to school. Sita stays at home.")
        assert len(sents) == 2

    def test_empty_tokenize(self):
        assert word_tokenize("") == []
        assert sentence_tokenize("") == []

    def test_char_ngrams(self):
        ngrams = char_ngrams("नमस्ते", 2)
        assert len(ngrams) > 0
        assert all(len(g) == 2 for g in ngrams)

    def test_word_ngrams(self):
        tokens = ["राम", "स्कूल", "जान्छ"]
        bigrams = word_ngrams(tokens, 2)
        assert ("राम", "स्कूल") in bigrams
        assert ("स्कूल", "जान्छ") in bigrams

    def test_lowercase_flag(self):
        tokens = word_tokenize("Hello World", lowercase=True)
        assert "hello" in tokens


# ── Stopwords tests ───────────────────────────────────────────────────────────

class TestStopwords:
    def test_remove_nepali_stopwords(self):
        tokens = ["राम", "र", "सीता", "को", "घर"]
        filtered = remove_stopwords(tokens, language="nepali")
        assert "राम" in filtered
        assert "र" not in filtered
        assert "को" not in filtered

    def test_remove_english_stopwords(self):
        tokens = ["Ram", "and", "Sita", "the", "house"]
        filtered = remove_stopwords(tokens, language="english")
        assert "Ram" in filtered
        assert "and" not in filtered
        assert "the" not in filtered

    def test_custom_stopwords(self):
        tokens = ["राम", "घर", "नेपाल"]
        filtered = remove_stopwords(tokens, custom_stopwords={"नेपाल"})
        assert "नेपाल" not in filtered
        assert "राम" in filtered

    def test_invalid_language(self):
        with pytest.raises(ValueError):
            remove_stopwords(["test"], language="french")

    def test_stopwords_set_not_empty(self):
        assert len(NEPALI_STOPWORDS) > 20


# ── Analyzer tests ────────────────────────────────────────────────────────────

class TestFrequencyAnalyzer:
    SAMPLE = "नेपाल एक सुन्दर देश हो। नेपालको राजधानी काठमाडौं हो। नेपाल हिमालयको देश हो।"

    def test_fit_returns_self(self):
        analyzer = FrequencyAnalyzer()
        result = analyzer.fit(self.SAMPLE)
        assert result is analyzer

    def test_top_words(self):
        analyzer = FrequencyAnalyzer(remove_stops=False).fit(self.SAMPLE)
        top = analyzer.top_words(3)
        words = [w for w, _ in top]
        assert "नेपाल" in words or "हो" in words  # most frequent

    def test_statistics_keys(self):
        analyzer = FrequencyAnalyzer().fit(self.SAMPLE)
        stats = analyzer.statistics()
        for key in ["detected_language", "num_sentences", "num_tokens",
                    "vocabulary_size", "type_token_ratio"]:
            assert key in stats

    def test_detected_language_nepali(self):
        analyzer = FrequencyAnalyzer().fit(self.SAMPLE)
        assert analyzer.statistics()["detected_language"] == "nepali"

    def test_vocabulary(self):
        analyzer = FrequencyAnalyzer(remove_stops=False).fit(self.SAMPLE)
        assert len(analyzer.vocabulary()) > 0

    def test_term_frequency(self):
        analyzer = FrequencyAnalyzer(remove_stops=False).fit(self.SAMPLE)
        tf = analyzer.term_frequency("नेपाल")
        assert 0 < tf <= 1.0

    def test_repr(self):
        analyzer = FrequencyAnalyzer().fit(self.SAMPLE)
        assert "FrequencyAnalyzer" in repr(analyzer)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])