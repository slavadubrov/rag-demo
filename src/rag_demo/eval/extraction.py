"""How many chunks of each type Docling produced for each document."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..ingest import load_chunks


@dataclass
class ExtractionStats:
    filename: str
    doc_id: str | None = None
    page_count: int = 0
    chunk_types: dict[str, int] = field(default_factory=dict)
    note: str = ""


def compute_extraction_stats(
    documents: list[dict], doc_manifest: dict
) -> list[ExtractionStats]:
    """One entry for each document of the corpus manifest, also if it is not indexed."""
    doc_ids = {Path(info["pdf_path"]).name: i for i, info in doc_manifest.items()}
    return [
        _stats(d["filename"], doc_ids.get(d["filename"]), doc_manifest)
        for d in documents
    ]


def _stats(filename: str, doc_id: str | None, doc_manifest: dict) -> ExtractionStats:
    if doc_id is None:
        return ExtractionStats(filename, note="not in the index")
    types = Counter(c.element_type for c in load_chunks(doc_id))
    return ExtractionStats(
        filename=filename,
        doc_id=doc_id,
        page_count=doc_manifest[doc_id]["page_count"],
        chunk_types=dict(types),
        note=""
        if types["table_chunk"] or types["figure_chunk"]
        else "no table and no figure found",
    )
