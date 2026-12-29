"""Find the chunks that may answer a question.

1. Two word lists sort the question into one of four kinds. No model is called.
2. The kind decides which chunk types are searched. A question about a table never
   searches the figures, and a question about a figure never searches the tables.
3. One vector search finds the ``top_k`` best chunks of these types.
4. The page texts of the three best chunks are added behind them, without a score.
   They show the model what stands around a hit.

The baseline makes one search in its own collection and adds nothing.
"""

from __future__ import annotations

import re

from .config import SETTINGS
from .embeddings import embed_query
from .index import page_text, search
from .schema import ElementType, Evidence

_TABLE_WORDS = re.compile(
    r"\b((table|row|column|cell|value|number|score|metric|benchmark|dataset|param|"
    r"parameter|token|layer)s?|accuracy|precision|recall|f1|bleu|rouge|how many|how much)\b",
    re.IGNORECASE,
)
_FIGURE_WORDS = re.compile(
    r"\b((figure|fig|diagram|chart|plot|graph|arrow|architecture|block|illustration|shape|"
    r"color|legend|trend|curve|image|picture|visual|show)s?|axis|axes)\b",
    re.IGNORECASE,
)

SEARCHED_TYPES: dict[str, tuple[ElementType, ...]] = {
    "table": ("table_chunk", "caption_chunk", "section_chunk", "page_fallback_chunk"),
    "figure": ("figure_chunk", "caption_chunk", "section_chunk", "page_fallback_chunk"),
    "mixed": (
        "table_chunk",
        "figure_chunk",
        "caption_chunk",
        "section_chunk",
        "page_fallback_chunk",
    ),
}
SEARCHED_TYPES["text"] = SEARCHED_TYPES["mixed"]


def infer_query_kind(question: str) -> str:
    """Return "table", "figure", "mixed" or "text" from the words of the question."""
    table = bool(_TABLE_WORDS.search(question))
    figure = bool(_FIGURE_WORDS.search(question))
    if table and figure:
        return "mixed"
    return "table" if table else "figure" if figure else "text"


def retrieve(
    question: str,
    mode: str,
    doc_ids: list[str] | None,
    top_k: int = 6,
) -> tuple[list[Evidence], dict]:
    """Return the chunks for the answer model, best first, and a debug record."""
    kind = infer_query_kind(question)
    vector = embed_query(question)
    if mode == "baseline":
        searched: tuple[str, ...] = ("page_fallback_chunk",)
        evidence = search(
            SETTINGS.baseline_collection, vector, limit=top_k, doc_ids=doc_ids
        )
    else:
        searched = SEARCHED_TYPES[kind]
        found = search(
            SETTINGS.multimodal_collection,
            vector,
            limit=2 * top_k,  # at most half of them are repeated captions
            doc_ids=doc_ids,
            element_types=searched,
        )
        evidence = _without_repeated_captions(found)[:top_k]
        evidence += _missing_page_texts(evidence)
    return evidence, {
        "kind": kind,
        "searched": list(searched),
        "evidence": [
            {
                "chunk_id": e.chunk.chunk_id,
                "type": e.chunk.element_type,
                "page": e.chunk.page_num,
                "score": None if e.score is None else round(e.score, 3),
            }
            for e in evidence
        ],
    }


def _without_repeated_captions(evidence: list[Evidence]) -> list[Evidence]:
    """Drop a caption if its figure was found too: both have the same text."""
    found = {e.chunk.chunk_id for e in evidence}
    return [e for e in evidence if e.chunk.parent_id not in found]


def _missing_page_texts(evidence: list[Evidence]) -> list[Evidence]:
    """The page texts of the three best chunks, unless the search found them already."""
    found = {e.chunk.chunk_id for e in evidence}
    pages = dict.fromkeys((e.chunk.doc_id, e.chunk.page_num) for e in evidence[:3])
    texts = [page_text(doc_id, page) for doc_id, page in pages]
    return [t for t in texts if t and t.chunk.chunk_id not in found]
