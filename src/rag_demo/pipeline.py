"""One question from start to end: retrieve the chunks, then answer.

``mode`` is "multimodal" (typed chunks and pictures) or "baseline" (plain page text).
"""

from __future__ import annotations

from collections.abc import Generator

from .answer import generate_answer, stream_answer
from .retrieve import retrieve
from .schema import AnswerPayload


def query(
    question: str,
    mode: str,
    doc_ids: list[str] | None,
    top_k: int = 6,
) -> AnswerPayload:
    evidence, debug = retrieve(question, mode=mode, doc_ids=doc_ids, top_k=top_k)
    payload = generate_answer(question, mode=mode, evidence=evidence)
    payload.debug.update(debug)
    return payload


def query_stream(
    question: str,
    mode: str,
    doc_ids: list[str] | None,
    top_k: int = 6,
) -> Generator[tuple[str, AnswerPayload | None], None, None]:
    """Yield ``(text so far, None)`` while the answer arrives, then ``(text, payload)``."""
    evidence, debug = retrieve(question, mode=mode, doc_ids=doc_ids, top_k=top_k)
    for partial, payload in stream_answer(question, mode=mode, evidence=evidence):
        if payload is not None:
            payload.debug.update(debug)
        yield partial, payload
