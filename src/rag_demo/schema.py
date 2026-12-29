"""Pydantic models for chunks, retrieved evidence and answers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ElementType = Literal[
    "section_chunk",
    "table_chunk",
    "figure_chunk",
    "caption_chunk",
    "page_fallback_chunk",
]


class BBox(BaseModel):
    """A place on the page in points, measured from the top left corner."""

    left: float
    top: float
    right: float
    bottom: float


class Chunk(BaseModel):
    """One typed retrieval unit."""

    chunk_id: str
    doc_id: str
    page_num: int
    element_type: ElementType
    text: str
    section_path: list[str] = Field(default_factory=list)
    bbox: BBox | None = None
    parent_id: str | None = None
    # Picture of the whole page.
    image_ref: str | None = None
    # Picture of the figure or table alone. The answer model gets this one if it exists.
    crop_ref: str | None = None
    table_markdown: str | None = None
    extra: dict = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    doc_id: str
    title: str
    pdf_path: str
    page_count: int
    chunk_count: int = 0


class Evidence(BaseModel):
    """One chunk that the answer model gets."""

    chunk: Chunk
    # Cosine similarity. None for a page text that was added without a search.
    score: float | None = None


class AnswerPayload(BaseModel):
    question: str
    mode: Literal["multimodal", "baseline"]
    answer: str
    evidence: list[Evidence] = Field(default_factory=list)
    debug: dict = Field(default_factory=dict)


class IngestReport(BaseModel):
    documents: list[DocumentSummary]
    multimodal_chunks: int
    baseline_chunks: int
    elapsed_seconds: float
