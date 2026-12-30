"""Query-focused snippet extraction and term highlighting."""

from __future__ import annotations

import re

from search_engine.analyzer import TextAnalyzer, stem_token

_WORD_SPAN_RE = re.compile(r"[^\W_]+")


def _truncate_leading(text: str, max_chars: int) -> str:
    """Return a clean word-boundary leading excerpt of at most max_chars."""
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    if cut <= 0:
        cut = max_chars
    return f"{text[:cut].rstrip()}..."


def generate_snippet(
    body: str,
    query: str,
    analyzer: TextAnalyzer,
    *,
    max_chars: int = 160,
    highlight_start: str = "<mark>",
    highlight_end: str = "</mark>",
) -> str:
    """Extract a concise excerpt centered on the densest query match cluster."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")

    clean_body = " ".join(body.split())
    if not clean_body:
        return ""

    query_terms = set(analyzer.analyze(query))
    if not query_terms:
        return _truncate_leading(clean_body, max_chars)

    # Locate character spans in the original-case text matching analyzed query terms.
    matches: list[tuple[int, int]] = []
    for match in _WORD_SPAN_RE.finditer(clean_body):
        raw_word = match.group(0)
        normalized = TextAnalyzer._normalize(raw_word)
        if len(normalized) < analyzer.min_token_length:
            continue
        if analyzer.remove_stopwords and normalized in analyzer.stopwords:
            continue
        term = stem_token(normalized) if analyzer.use_stemming else normalized
        if term in query_terms:
            matches.append((match.start(), match.end()))

    if not matches:
        return _truncate_leading(clean_body, max_chars)

    # Two-pointer O(m) scan to find the max_chars window covering the most hits.
    best_left = 0
    best_count = 0
    right = 0
    for left, (left_start, _) in enumerate(matches):
        while right < len(matches) and matches[right][1] - left_start <= max_chars:
            right += 1
        count = right - left
        if count > best_count:
            best_count = count
            best_left = left

    cluster_start, first_match_end = matches[best_left]
    leading_context = min(40, max_chars // 4)
    win_start = max(0, cluster_start - leading_context)
    win_end = min(len(clean_body), win_start + max_chars)
    if win_end == len(clean_body):
        win_start = max(0, win_end - max_chars)

    # Snap window edges to whitespace without chopping the primary matched token.
    if win_start > 0 and clean_body[win_start - 1] != " ":
        space_idx = clean_body.find(" ", win_start, cluster_start)
        if space_idx != -1:
            win_start = space_idx + 1

    if win_end < len(clean_body) and clean_body[win_end] != " ":
        min_end = min(first_match_end, win_end)
        space_idx = clean_body.rfind(" ", min_end, win_end)
        if space_idx != -1:
            win_end = space_idx

    parts: list[str] = []
    cursor = win_start
    for m_start, m_end in matches:
        if m_end <= win_start:
            continue
        if m_start >= win_end:
            break
        h_start = max(m_start, win_start)
        h_end = min(m_end, win_end)
        parts.append(clean_body[cursor:h_start])
        parts.append(f"{highlight_start}{clean_body[h_start:h_end]}{highlight_end}")
        cursor = h_end
    parts.append(clean_body[cursor:win_end])

    snippet = "".join(parts).strip()
    if win_start > 0:
        snippet = f"...{snippet}"
    if win_end < len(clean_body):
        snippet = f"{snippet}..."
    return snippet
