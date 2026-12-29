"""Answer a question from the retrieved chunks, and check the citations of the answer.

``stream_answer`` yields the text while it arrives. ``generate_answer`` returns the
complete answer in one piece. Both make one model call. Without an API key they return
the best chunk instead of an answer.
"""

from __future__ import annotations

import base64
import logging
import re
from collections.abc import Generator
from pathlib import Path

from .config import SETTINGS
from .schema import AnswerPayload, Evidence

logger = logging.getLogger(__name__)

MAX_IMAGES = 3
MAX_OUTPUT_TOKENS = 8192  # the reasoning of the model counts too
TIMEOUT_SECONDS = 60.0

SYSTEM_PROMPT = """You are a careful research assistant answering questions about PDFs.
Rules:
- Use ONLY the supplied evidence (text, tables, page images). Do not draw from outside knowledge.
- Every factual claim must end with a citation in the form [doc_id, p.X].
- If the evidence is insufficient, reply: "Evidence is insufficient to answer confidently." and explain what is missing.
- Tables and figures may carry the answer. Inspect images carefully when text alone is ambiguous.
- Keep answers concise (under 200 words unless the question requires depth).
"""

CITATION_RE = re.compile(r"\[([a-z0-9_\-./]+)\s*,\s*p\.?\s*(\d+)\]")


# --------------------------------------------------------------------------- #
# The message to the model: the question, the text of the chunks, the pictures
# --------------------------------------------------------------------------- #


def _build_messages(
    question: str, evidence: list[Evidence], images: list[tuple[Evidence, str]]
) -> list[dict]:
    text = "\n\n---\n\n".join(
        _evidence_text(i, e) for i, e in enumerate(evidence, start=1)
    )
    content: list[dict] = [
        {
            "type": "text",
            "text": f"Question: {question}\n\nText evidence:\n\n{text or '(none)'}",
        }
    ]
    for e, path in images:
        kind = "Crop" if path == e.chunk.crop_ref else "Page"
        data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        content += [
            {
                "type": "text",
                "text": (
                    f"{kind} image from {e.chunk.doc_id}, page {e.chunk.page_num}, "
                    f"element {e.chunk.element_type}:"
                ),
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{data}",
                    "detail": "high",
                },
            },
        ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _evidence_text(number: int, e: Evidence) -> str:
    c = e.chunk
    section = f" section={' / '.join(c.section_path)}" if c.section_path else ""
    return (
        f"[{number}] doc={c.doc_id} page={c.page_num} type={c.element_type}{section}\n"
        f"{c.text.strip()}"
    )


def select_images(evidence: list[Evidence]) -> list[tuple[Evidence, str]]:
    """Pick at most three pictures, one per page: figures and tables first, then pages.

    A chunk with a crop gives the crop, any other chunk the picture of its page.
    """
    typed = ("figure_chunk", "table_chunk", "caption_chunk")
    ordered = sorted(evidence, key=lambda e: e.chunk.element_type not in typed)
    picks: dict[tuple[str, int], tuple[Evidence, str]] = {}
    for e in ordered:
        page = (e.chunk.doc_id, e.chunk.page_num)
        path = next(
            (
                p
                for p in (e.chunk.crop_ref, e.chunk.image_ref)
                if p and Path(p).exists()
            ),
            None,
        )
        if path and page not in picks:
            picks[page] = (e, path)
        if len(picks) == MAX_IMAGES:
            break
    return list(picks.values())


# --------------------------------------------------------------------------- #
# The citation check
# --------------------------------------------------------------------------- #


def check_citations(answer: str, evidence: list[Evidence]) -> dict:
    """Compare each ``[doc_id, p.X]`` in the answer with the pages that were retrieved.

    The check finds invented pages. It does not tell whether a claim is true.
    A shortened document id counts, because models often write "resnet" for
    "resnet_2015_1e0651b6".
    """
    retrieved = {(e.chunk.doc_id, e.chunk.page_num) for e in evidence}
    valid: list[dict] = []
    invalid: list[dict] = []
    for doc_id, page in CITATION_RE.findall(answer.lower()):
        ok = any(
            int(page) == page_num and (doc_id in retrieved_id or retrieved_id in doc_id)
            for retrieved_id, page_num in retrieved
        )
        (valid if ok else invalid).append({"doc_id": doc_id, "page_num": int(page)})
    return {
        "cited": valid + invalid,
        "valid_count": len(valid),
        "invalid_count": len(invalid),
    }


# --------------------------------------------------------------------------- #
# The answer
# --------------------------------------------------------------------------- #


def generate_answer(
    question: str, mode: str, evidence: list[Evidence]
) -> AnswerPayload:
    """The complete answer, for the command line and the evaluation."""
    *_, (_text, payload) = stream_answer(question, mode, evidence)
    assert payload is not None  # the last item of the stream always has it
    return payload


def stream_answer(
    question: str, mode: str, evidence: list[Evidence]
) -> Generator[tuple[str, AnswerPayload | None], None, None]:
    """Yield ``(text so far, None)`` for each piece, then once ``(text, payload)``."""
    if not SETTINGS.openai_api_key:
        payload = _offline_answer(question, mode, evidence)
        yield payload.answer, payload
        return

    from openai import OpenAI

    images = select_images(evidence) if mode == "multimodal" else []
    text = ""
    try:
        stream = OpenAI(api_key=SETTINGS.openai_api_key).chat.completions.create(
            model=SETTINGS.answer_model,
            messages=_build_messages(question, evidence, images),
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            timeout=TIMEOUT_SECONDS,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                text += chunk.choices[0].delta.content
                yield text, None
    except Exception as e:
        logger.exception("The model call failed")
        text = f"[The model call failed: {e}]"
        yield text, None

    yield (
        text,
        AnswerPayload(
            question=question,
            mode=mode,
            answer=text.strip(),
            evidence=evidence,
            debug={
                "images_attached": len(images),
                "citation_check": check_citations(text, evidence),
            },
        ),
    )


def _offline_answer(
    question: str, mode: str, evidence: list[Evidence]
) -> AnswerPayload:
    """Without a key: show the best chunk instead of an answer."""
    if evidence:
        best = evidence[0].chunk
        excerpt = " ".join(best.text.split())[:400]
        text = (
            "[OFFLINE MODE: no OPENAI_API_KEY]\n\n"
            f"Best chunk (page {best.page_num}, {best.element_type}):\n\n> {excerpt}\n\n"
            f"[{best.doc_id}, p.{best.page_num}]"
        )
    else:
        text = "[OFFLINE MODE: no OPENAI_API_KEY] Nothing was retrieved."
    return AnswerPayload(question=question, mode=mode, answer=text, evidence=evidence)
