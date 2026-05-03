"""
Language detection for Nepali (Devanagari script) and English text.
Uses Unicode range analysis — no external dependencies required.
"""

import re
import unicodedata


# Unicode ranges
DEVANAGARI_RANGE = (0x0900, 0x097F)
LATIN_RANGE = (0x0041, 0x007A)


def _char_counts(text: str) -> dict:
    """Count Devanagari, Latin, and other characters in text."""
    counts = {"devanagari": 0, "latin": 0, "other": 0}
    for ch in text:
        cp = ord(ch)
        if DEVANAGARI_RANGE[0] <= cp <= DEVANAGARI_RANGE[1]:
            counts["devanagari"] += 1
        elif LATIN_RANGE[0] <= cp <= LATIN_RANGE[1] or 0x0061 <= cp <= 0x007A:
            counts["latin"] += 1
        elif ch.strip():
            counts["other"] += 1
    return counts


def detect_language(text: str) -> dict:
    """
    Detect the language of input text.

    Returns a dict with:
      - language: 'nepali', 'english', 'mixed', or 'unknown'
      - confidence: float between 0 and 1
      - script_ratio: {'devanagari': float, 'latin': float}

    Example:
        >>> detect_language("नमस्ते, मेरो नाम राम हो।")
        {'language': 'nepali', 'confidence': 0.98, 'script_ratio': {...}}
    """
    if not text or not text.strip():
        return {"language": "unknown", "confidence": 0.0, "script_ratio": {}}

    counts = _char_counts(text)
    total = counts["devanagari"] + counts["latin"]

    if total == 0:
        return {"language": "unknown", "confidence": 0.0, "script_ratio": {"devanagari": 0.0, "latin": 0.0}}

    dev_ratio = counts["devanagari"] / total
    lat_ratio = counts["latin"] / total

    if dev_ratio >= 0.80:
        lang, confidence = "nepali", round(dev_ratio, 4)
    elif lat_ratio >= 0.80:
        lang, confidence = "english", round(lat_ratio, 4)
    elif dev_ratio > 0.1 and lat_ratio > 0.1:
        lang = "mixed"
        confidence = round(1 - abs(dev_ratio - lat_ratio), 4)
    else:
        lang, confidence = "unknown", 0.0

    return {
        "language": lang,
        "confidence": confidence,
        "script_ratio": {
            "devanagari": round(dev_ratio, 4),
            "latin": round(lat_ratio, 4),
        },
        "char_counts": counts,
    }


def is_nepali(text: str, threshold: float = 0.5) -> bool:
    """Quick boolean check — is this text predominantly Nepali?"""
    result = detect_language(text)
    return result["script_ratio"].get("devanagari", 0) >= threshold