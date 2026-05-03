"""
Tokenizer for Nepali (Devanagari) and English text.

Nepali does not use spaces consistently the way English does, and uses
the danda (।) and double danda (॥) as sentence terminators instead of periods.
This module handles these nuances without requiring external NLP libraries.
"""

import re
from typing import List


# Sentence boundary markers in Devanagari
DANDA = "।"
DOUBLE_DANDA = "॥"

# Punctuation to strip from tokens
STRIP_CHARS = r"""!\"#$%&'()*+,-./:;<=>?@[\]^_`{|}~।॥"""


def word_tokenize(text: str, lowercase: bool = False) -> List[str]:
    """
    Tokenize text into words. Works for both Nepali and English.

    - Splits on whitespace and common punctuation
    - Strips leading/trailing punctuation from tokens
    - Filters empty tokens

    Args:
        text: Input string (Nepali, English, or mixed)
        lowercase: If True, lowercases English characters (Devanagari unaffected)

    Returns:
        List of word tokens

    Example:
        >>> word_tokenize("नमस्ते, मेरो नाम राम हो।")
        ['नमस्ते', 'मेरो', 'नाम', 'राम', 'हो']
    """
    if not text or not text.strip():
        return []

    if lowercase:
        text = text.lower()

    # Split on whitespace, danda, and common punctuation
    tokens = re.split(r'[\s\u0964\u0965,;:!?\"\'\(\)\[\]\{\}]+', text)

    # Strip residual punctuation from each token
    cleaned = []
    for tok in tokens:
        tok = tok.strip(STRIP_CHARS).strip()
        if tok:
            cleaned.append(tok)

    return cleaned


def sentence_tokenize(text: str) -> List[str]:
    """
    Split text into sentences.

    Handles:
      - Nepali dandas (।  ॥)
      - English periods, exclamation marks, question marks
      - Mixed text

    Args:
        text: Input string

    Returns:
        List of sentence strings

    Example:
        >>> sentence_tokenize("राम स्कूल जान्छ। सीता घर बस्छिन्।")
        ['राम स्कूल जान्छ', 'सीता घर बस्छिन्']
    """
    if not text or not text.strip():
        return []

    # Split on Devanagari dandas and standard sentence terminators
    sentences = re.split(r'[।॥]+|(?<=[.!?])\s+', text)

    cleaned = []
    for sent in sentences:
        sent = sent.strip()
        if sent:
            cleaned.append(sent)

    return cleaned


def char_ngrams(text: str, n: int = 2) -> List[str]:
    """
    Generate character n-grams from text (useful for language modeling).

    Args:
        text: Input string
        n: n-gram size (default: bigrams)

    Returns:
        List of character n-gram strings

    Example:
        >>> char_ngrams("नमस्ते", 2)
        ['नम', 'मस', 'स्', '्त', 'ते']
    """
    text = text.replace(" ", "")
    return [text[i:i+n] for i in range(len(text) - n + 1)]


def word_ngrams(tokens: List[str], n: int = 2) -> List[tuple]:
    """
    Generate word n-grams from a list of tokens.

    Args:
        tokens: List of word tokens
        n: n-gram size

    Returns:
        List of tuples representing word n-grams
    """
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]