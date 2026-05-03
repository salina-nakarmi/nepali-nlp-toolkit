"""
Command-line interface for the Nepali NLP Toolkit.

Usage examples:
    python -m nepali_nlp.cli detect "नमस्ते, मेरो नाम राम हो।"
    python -m nepali_nlp.cli tokenize "राम स्कूल जान्छ। सीता घर बस्छिन्।"
    python -m nepali_nlp.cli analyze "नेपाल एक सुन्दर देश हो।"
    python -m nepali_nlp.cli analyze --file mytext.txt
"""

import sys
import argparse
import json

from .detector import detect_language
from .tokenizer import word_tokenize, sentence_tokenize
from .stopwords import remove_stopwords
from .analyzer import FrequencyAnalyzer


def cmd_detect(args):
    text = _get_text(args)
    result = detect_language(text)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_tokenize(args):
    text = _get_text(args)
    if args.sentences:
        tokens = sentence_tokenize(text)
        label = "Sentences"
    else:
        tokens = word_tokenize(text)
        label = "Words"

    print(f"\n{label} ({len(tokens)} total):")
    for i, t in enumerate(tokens, 1):
        print(f"  {i:3}. {t}")


def cmd_stopwords(args):
    text = _get_text(args)
    tokens = word_tokenize(text)
    filtered = remove_stopwords(tokens, language=args.lang)
    removed = [t for t in tokens if t not in filtered]

    print(f"\nOriginal tokens  ({len(tokens)}): {tokens}")
    print(f"Removed stopwords ({len(removed)}): {removed}")
    print(f"Filtered tokens  ({len(filtered)}): {filtered}")


def cmd_analyze(args):
    text = _get_text(args)
    analyzer = FrequencyAnalyzer(remove_stops=not args.keep_stops)
    analyzer.fit(text)

    stats = analyzer.statistics()
    print("\n── Statistics ──────────────────────────────")
    for k, v in stats.items():
        print(f"  {k:<35} {v}")

    print(f"\n── Top {args.top} Words ─────────────────────────")
    for word, count in analyzer.top_words(args.top):
        bar = "█" * count
        print(f"  {word:<20} {count:>4}  {bar}")


def _get_text(args) -> str:
    if hasattr(args, "file") and args.file:
        with open(args.file, encoding="utf-8") as f:
            return f.read()
    if not args.text:
        print("Error: provide text as argument or use --file", file=sys.stderr)
        sys.exit(1)
    return " ".join(args.text)


def main():
    parser = argparse.ArgumentParser(
        prog="nepali-nlp",
        description="Nepali NLP Toolkit — preprocessing tools for Nepali language text",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # detect
    p_detect = subparsers.add_parser("detect", help="Detect language of text")
    p_detect.add_argument("text", nargs="*", help="Input text")
    p_detect.add_argument("--file", help="Read text from file")
    p_detect.set_defaults(func=cmd_detect)

    # tokenize
    p_tok = subparsers.add_parser("tokenize", help="Tokenize text into words or sentences")
    p_tok.add_argument("text", nargs="*", help="Input text")
    p_tok.add_argument("--file", help="Read text from file")
    p_tok.add_argument("--sentences", action="store_true", help="Split into sentences instead of words")
    p_tok.set_defaults(func=cmd_tokenize)

    # stopwords
    p_sw = subparsers.add_parser("stopwords", help="Remove stopwords from text")
    p_sw.add_argument("text", nargs="*", help="Input text")
    p_sw.add_argument("--file", help="Read text from file")
    p_sw.add_argument("--lang", default="nepali", choices=["nepali", "english", "both"],
                      help="Stopword language (default: nepali)")
    p_sw.set_defaults(func=cmd_stopwords)

    # analyze
    p_ana = subparsers.add_parser("analyze", help="Frequency analysis of text")
    p_ana.add_argument("text", nargs="*", help="Input text")
    p_ana.add_argument("--file", help="Read text from file")
    p_ana.add_argument("--top", type=int, default=10, help="Number of top words to show")
    p_ana.add_argument("--keep-stops", action="store_true", help="Don't remove stopwords")
    p_ana.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()