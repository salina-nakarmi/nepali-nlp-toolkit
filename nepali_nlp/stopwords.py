"""
Nepali stopwords list and filtering utilities.

Stopwords are common function words that carry little semantic meaning
and are typically removed before NLP tasks like topic modeling,
keyword extraction, and machine translation preprocessing.

Sources: curated from common Nepali linguistic resources and corpora.
"""

from typing import List, Set


NEPALI_STOPWORDS: Set[str] = {
    # Pronouns
    "म", "हामी", "तिमी", "तपाई", "उ", "उनी", "उहाँ", "यो", "त्यो",
    "यी", "ती", "आफ्नो", "आफू", "हाम्रो", "तिम्रो", "उनको",

    # Postpositions / case markers
    "को", "का", "की", "मा", "बाट", "सँग", "लाई", "भन्दा", "सम्म",
    "देखि", "तर्फ", "निम्ति", "लागि", "द्वारा", "भित्र", "बाहिर",

    # Conjunctions
    "र", "तर", "वा", "किनकि", "यदि", "भने", "अनि", "नत्र", "त्यसैले",
    "पनि", "नि", "हो", "होइन", "भएको", "भएकी", "छ", "छन्", "थियो",
    "थिए", "थिइन्", "हुन्छ", "हुन्", "गर्छ", "गर्छन्",

    # Common verbs (auxiliary)
    "छु", "छौं", "छौ", "हुनु", "गर्नु", "भन्नु", "जानु", "आउनु",
    "गरेको", "गरेकी", "गर्दा", "गर्दै", "गरी", "भई", "भएर",

    # Question words
    "के", "कहाँ", "कहिले", "कसरी", "कसले", "किन", "कुन", "कति",

    # Numbers / determiners
    "एक", "दुई", "यहाँ", "त्यहाँ", "अब", "अहिले", "फेरि", "पनि",
    "नै", "मात्र", "पनि", "जस्तो", "जति", "सबै", "कोही", "केही",

    # Common particles
    "ले", "ने", "चाहिँ", "भने", "त", "नि", "है", "न",
}

# English stopwords (common subset)
ENGLISH_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall",
    "this", "that", "these", "those", "it", "its", "i", "we", "you",
    "he", "she", "they", "my", "your", "his", "her", "our", "their",
    "not", "no", "nor", "so", "yet", "as", "if", "then", "than",
}


def remove_stopwords(
    tokens: List[str],
    language: str = "nepali",
    custom_stopwords: Set[str] = None,
) -> List[str]:
    """
    Remove stopwords from a list of tokens.

    Args:
        tokens: List of word tokens
        language: 'nepali', 'english', or 'both'
        custom_stopwords: Additional stopwords to include

    Returns:
        Filtered list of tokens with stopwords removed

    Example:
        >>> remove_stopwords(['राम', 'र', 'सीता', 'को', 'घर'])
        ['राम', 'सीता', 'घर']
    """
    if language == "nepali":
        stopwords = NEPALI_STOPWORDS.copy()
    elif language == "english":
        stopwords = ENGLISH_STOPWORDS.copy()
    elif language == "both":
        stopwords = NEPALI_STOPWORDS | ENGLISH_STOPWORDS
    else:
        raise ValueError(f"Unknown language '{language}'. Use 'nepali', 'english', or 'both'.")

    if custom_stopwords:
        stopwords |= custom_stopwords

    return [tok for tok in tokens if tok not in stopwords and tok.lower() not in stopwords]


def get_stopwords(language: str = "nepali") -> Set[str]:
    """Return the stopword set for the given language."""
    if language == "nepali":
        return NEPALI_STOPWORDS.copy()
    elif language == "english":
        return ENGLISH_STOPWORDS.copy()
    elif language == "both":
        return NEPALI_STOPWORDS | ENGLISH_STOPWORDS
    else:
        raise ValueError(f"Unknown language '{language}'.")