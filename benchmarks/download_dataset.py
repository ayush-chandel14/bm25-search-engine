"""Stream Wikimedia pages-articles.xml.bz2 dumps directly into local JSONL corpora."""

from __future__ import annotations

import argparse
import bz2
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from search_engine.corpus import write_jsonl_documents
from search_engine.index import Document

SOURCES: dict[str, str] = {
    "simplewiki": (
        "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2"
    ),
    "enwiki": ("https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"),
}
USER_AGENT = (
    "bm25-search-engine-benchmark/0.1 (https://github.com/ayush-chandel14/bm25-search-engine)"
)

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REF_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^/>]*/>", re.DOTALL | re.IGNORECASE)
_DROP_LINK_RE = re.compile(r"\[\[(?:File|Image|Category|Media|Wikipedia):[^\]]*\]\]", re.IGNORECASE)
_PIPE_LINK_RE = re.compile(r"\[\[[^|\]]*\|([^\]]+)\]\]")
_PLAIN_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
_EXT_LINK_RE = re.compile(r"\[https?://[^\s\]]+(?:\s+([^\]]+))?\]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HEADING_RE = re.compile(r"={2,}\s*([^=]+?)\s*={2,}")
_QUOTES_RE = re.compile(r"'{2,}")
_WHITESPACE_RE = re.compile(r"\s+")


def _strip_nested_blocks(text: str, open_delim: str, close_delim: str) -> str:
    """Remove arbitrarily nested delimiter blocks (e.g. {{...}} or {|...|}) in O(n)."""
    out: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    o_len = len(open_delim)
    c_len = len(close_delim)

    while i < n:
        if text.startswith(open_delim, i):
            depth += 1
            i += o_len
        elif depth > 0 and text.startswith(close_delim, i):
            depth -= 1
            i += c_len
            if depth == 0:
                out.append(" ")
        elif depth == 0:
            out.append(text[i])
            i += 1
        else:
            i += 1
    return "".join(out)


def clean_wikitext(raw: str, *, max_chars: int = 1_200) -> str:
    """Strip nested MediaWiki templates/tables/markup and return plain-text prose."""
    # Scan deep enough to clear multi-kilobyte {{Infobox ...}} headers completely.
    text = raw[: max_chars * 16]
    text = _COMMENT_RE.sub(" ", text)
    text = _REF_RE.sub(" ", text)
    text = _strip_nested_blocks(text, "{|", "|}")
    text = _strip_nested_blocks(text, "{{", "}}")
    text = _DROP_LINK_RE.sub(" ", text)
    text = _PIPE_LINK_RE.sub(r"\1", text)
    text = _PLAIN_LINK_RE.sub(r"\1", text)
    text = _EXT_LINK_RE.sub(lambda m: m.group(1) or " ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _HEADING_RE.sub(r" \1 ", text)
    text = _QUOTES_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text[:max_chars].strip()


def iter_pages_articles(
    compressed_stream: BinaryIO,
    *,
    limit: int,
    min_body_chars: int = 80,
    max_body_chars: int = 1_200,
) -> Iterator[Document]:
    """Stream namespace-0 non-redirect articles from a bzip2 MediaWiki XML stream."""
    seen_titles: set[str] = set()
    emitted = 0

    with bz2.BZ2File(compressed_stream, mode="rb") as xml_stream:
        context = ET.iterparse(xml_stream, events=("start", "end"))
        _, root = next(context)

        ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
        page_tag = f"{ns}page"
        title_tag = f"{ns}title"
        ns_tag = f"{ns}ns"
        redirect_tag = f"{ns}redirect"
        text_path = f"{ns}revision/{ns}text"

        for event, elem in context:
            if event != "end" or elem.tag != page_tag:
                continue

            page_ns = elem.findtext(ns_tag)
            is_redirect = elem.find(redirect_tag) is not None
            title = (elem.findtext(title_tag) or "").strip()
            raw_body = elem.findtext(text_path) or ""

            # Clear parsed XML nodes immediately so memory stays flat.
            elem.clear()
            root.clear()

            if page_ns != "0" or is_redirect or not title or title in seen_titles:
                continue

            body = clean_wikitext(raw_body, max_chars=max_body_chars)
            if len(body) < min_body_chars:
                continue

            seen_titles.add(title)
            emitted += 1
            if emitted % 2_500 == 0 or emitted == limit:
                print(f"\rExtracted {emitted:,} / {limit:,} articles...", end="", flush=True)

            yield Document(doc_id=f"wiki-{emitted:06d}", title=title, body=body)
            if emitted >= limit:
                break

    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=sorted(SOURCES),
        default="simplewiki",
        help="Wikimedia dump to stream (default: simplewiki)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50_000,
        help="Maximum number of articles to extract (default: 50000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/wiki_50k.jsonl"),
        help="Output JSONL path (default: data/wiki_50k.jsonl)",
    )
    parser.add_argument(
        "--min-body-chars",
        type=int,
        default=80,
        help="Skip stub articles shorter than this length (default: 80)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    url = SOURCES[args.source]
    print(f"Streaming up to {args.limit:,} articles from {url}...")

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        docs = iter_pages_articles(
            resp,
            limit=args.limit,
            min_body_chars=args.min_body_chars,
        )
        count = write_jsonl_documents(docs, args.output)

    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Done: wrote {count:,} documents to {args.output} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
