"""Streaming JSONL corpus reader and writer."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from search_engine.index import Document


def write_jsonl_documents(docs: Iterable[Document], path: str | Path) -> int:
    """Write documents to a UTF-8 JSONL file and return the number written."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            record = {"doc_id": doc.doc_id, "title": doc.title, "body": doc.body}
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def iter_jsonl_documents(path: str | Path, *, limit: int | None = None) -> Iterator[Document]:
    """Lazily yield Document records from a JSONL file."""
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    if limit == 0:
        return

    yielded = 0
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                doc = Document(
                    doc_id=str(record["doc_id"]),
                    title=str(record["title"]),
                    body=str(record["body"]),
                )
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Malformed JSONL record on line {line_num}") from exc

            yield doc
            yielded += 1
            if limit is not None and yielded >= limit:
                break
