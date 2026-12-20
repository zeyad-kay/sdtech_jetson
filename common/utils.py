"""Small helpers shared by the services: transcript segments, fuzzy text matching, JSON shapes."""

import json
import re
from pathlib import Path
from typing import Any, Optional, Union


def read_segments(path: Union[str, Path]) -> list[dict]:
    """The segments in an ASR segments.json, ordered by segment_id; [] if it can't be read right now.

    Each is {"segment_id", "start", "end", "text": [{"word", "start", "end"}]}.
    """
    try:
        with open(path, encoding="utf-8") as f:
            segments = json.load(f)
    except (FileNotFoundError, ValueError):
        return []
    if not isinstance(segments, list):
        return []
    return sorted((s for s in segments if isinstance(s, dict)), key=lambda s: s.get("segment_id", 0))


def normalize(text: Optional[str]) -> str:
    """Lowercase alphanumerics separated by single spaces, for fuzzy text matching."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())).strip()


def word_tokens(words: list[dict]) -> list[tuple[str, int]]:
    """The normalized tokens of timed words ({"word", "start", "end"}), each with the index of the
    word it came from ("BP's" gives two tokens, "bp" and "s"); the input of quote_time()."""
    tokens: list[tuple[str, int]] = []
    for i, w in enumerate(words):
        tokens.extend((t, i) for t in normalize(w.get("word")).split())
    return tokens


def quote_time(quote: str, tokens: list[tuple[str, int]], words: list[dict]) -> Optional[float]:
    """Start time of the quote in the words, or None if it isn't there word for word.

    tokens is word_tokens(words). The quote must be one continuous run of the words, in order,
    with nothing changed, added or left out in between; only case and punctuation are ignored
    (normalize). It may be any part of the words ("fell off a ladder" of "He fell off a ladder
    about three metres"). When it occurs more than once, the first is taken.
    """
    q = normalize(quote).split()
    if not q:
        return None
    t = [tok for tok, _ in tokens]
    for i in range(len(t) - len(q) + 1):
        if t[i:i + len(q)] == q:
            return words[tokens[i][1]].get("start")
    return None


def as_list(value: Any) -> list:
    """A value stored either as one object or as a list, as a list: {} and None give [],
    another dict gives [it], a list is returned as is, anything else gives []."""
    if isinstance(value, dict):
        return [value] if value else []
    return value if isinstance(value, list) else []
