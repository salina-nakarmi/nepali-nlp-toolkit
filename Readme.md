# 🇳🇵 Nepali NLP Toolkit

A lightweight, **zero-dependency** NLP preprocessing library for Nepali (Devanagari script) and English text. Built as a foundation for language technology tasks such as Machine Translation, Speech Recognition preprocessing, and RAG (Retrieval-Augmented Generation) pipelines targeting Nepal's languages.

---

## Features

| Module | Description |
|---|---|
| `detector` | Language detection via Unicode script analysis (Nepali / English / Mixed) |
| `tokenizer` | Word & sentence tokenization with proper Devanagari danda (।) handling |
| `stopwords` | Curated Nepali stopword list (postpositions, pronouns, conjunctions) with filtering |
| `analyzer` | Corpus frequency analysis, type-token ratio, vocabulary statistics |

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/nepali-nlp-toolkit.git
cd nepali-nlp-toolkit
# No external dependencies required — pure Python 3.8+
```

---

## Quick Start

```python
from nepali_nlp import detect_language, word_tokenize, remove_stopwords, FrequencyAnalyzer

text = "काठमाडौं नेपालको राजधानी हो। यो हिमालयको फेदीमा अवस्थित छ।"

# 1. Detect language
print(detect_language(text))
# {'language': 'nepali', 'confidence': 0.98, 'script_ratio': {'devanagari': 0.98, 'latin': 0.0}, ...}

# 2. Tokenize
words = word_tokenize(text)
# ['काठमाडौं', 'नेपालको', 'राजधानी', 'हो', 'यो', 'हिमालयको', 'फेदीमा', 'अवस्थित', 'छ']

# 3. Remove stopwords
content_words = remove_stopwords(words, language='nepali')
# ['काठमाडौं', 'नेपालको', 'राजधानी', 'हिमालयको', 'फेदीमा', 'अवस्थित']

# 4. Frequency analysis
analyzer = FrequencyAnalyzer().fit(text)
print(analyzer.statistics())
print(analyzer.top_words(5))
```

---

## API Reference

### `detect_language(text: str) → dict`

Detects script using Unicode codepoint ranges (Devanagari: U+0900–U+097F).

```python
detect_language("नमस्ते Hello")
# {'language': 'mixed', 'confidence': 0.75, 'script_ratio': {'devanagari': 0.5, 'latin': 0.5}, ...}
```

### `word_tokenize(text: str, lowercase: bool = False) → List[str]`

Splits text on whitespace and punctuation, strips dandas and other markers.

### `sentence_tokenize(text: str) → List[str]`

Splits on `।` (danda), `॥` (double danda), and standard English terminators.

### `remove_stopwords(tokens, language='nepali', custom_stopwords=None) → List[str]`

Filters using a curated list of 80+ Nepali stopwords (postpositions, pronouns, auxiliaries). Supports `'nepali'`, `'english'`, or `'both'`.

### `FrequencyAnalyzer`

```python
analyzer = FrequencyAnalyzer(remove_stops=True, language='auto')
analyzer.fit(text)

analyzer.top_words(10)        # [(word, count), ...]
analyzer.statistics()         # dict of corpus stats
analyzer.vocabulary()         # set of unique word types
analyzer.term_frequency(word) # normalized TF score
```

---

## CLI Usage

```bash
# Detect language
python -m nepali_nlp.cli detect "नमस्ते, मेरो नाम राम हो।"

# Tokenize into words
python -m nepali_nlp.cli tokenize "राम स्कूल जान्छ। सीता घर बस्छिन्।"

# Tokenize into sentences
python -m nepali_nlp.cli tokenize --sentences "राम स्कूल जान्छ। सीता घर बस्छिन्।"

# Remove stopwords
python -m nepali_nlp.cli stopwords "राम र सीता नेपालको जंगलमा गए।"

# Frequency analysis (from file)
python -m nepali_nlp.cli analyze --file mytext.txt --top 15
```

---

## Running Tests

```bash
python -m pytest tests/ -v
# 27 passed in 0.04s
```

---

## Project Structure

```
nepali-nlp-toolkit/
├── nepali_nlp/
│   ├── __init__.py      # Public API exports
│   ├── detector.py      # Language detection
│   ├── tokenizer.py     # Word/sentence tokenization, n-grams
│   ├── stopwords.py     # Nepali & English stopword lists + filtering
│   ├── analyzer.py      # Frequency analysis & corpus statistics
│   └── cli.py           # Command-line interface
├── tests/
│   └── test_toolkit.py  # 27 unit tests
├── demo.ipynb           # Interactive demo notebook
└── README.md
```

---

## Relevance to Nepali NLP Research

This toolkit addresses core preprocessing challenges in low-resource Nepali NLP:

- **Danda handling**: Unlike English, Nepali uses `।` and `॥` as sentence boundaries — standard NLP libraries often fail here.
- **Morphological complexity**: Nepali is agglutinative; postpositions like `को`, `मा`, `बाट` attach to nouns and must be treated as stopwords carefully.
- **Mixed-script text**: Code-switching between Nepali and English is common in digital text; the detector handles this gracefully.
- **Zero dependencies**: Designed to work without NLTK, spaCy, or other libraries, making it easy to integrate into research pipelines.

### Potential Extensions
- Morphological stemmer / suffix stripper for Nepali
- Named Entity Recognition with rule-based patterns
- Devanagari ↔ Roman transliteration
- Integration with Nepali corpora on HuggingFace

---

## License

MIT License — free to use for research and commercial purposes.

---

*Built as part of an interest in low-resource NLP for Nepal's languages.*