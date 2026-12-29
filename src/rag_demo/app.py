"""The web page: ask a question and read the answers of both pipelines side by side."""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import gradio as gr

from .answer import select_images
from .config import SETTINGS, UPLOAD_DIR
from .index import (
    embedding_mismatch,
    ingest_single_pdf,
    list_documents,
    rebuild_index,
)
from .pipeline import query_stream
from .schema import AnswerPayload

logger = logging.getLogger(__name__)

SAMPLE_QUESTIONS = [
    "What does Figure 1 in the ResNet paper actually show?",
    "What is the architecture of the Transformer encoder block?",
    "Compare the parameters and depth of ResNet-50 vs ResNet-152.",
    "How does the RAG paper combine the retriever with the generator at training time?",
    "Which BLEU scores does the Transformer report on WMT 2014 EN-DE and EN-FR?",
    "Which chart in the OECD report shows the largest gap between target and actual?",
]

MODES = {
    "Side by side": ("multimodal", "baseline"),
    "Multimodal": ("multimodal",),
    "Baseline (text only)": ("baseline",),
}

CHUNK_COLUMNS = {
    "pipeline": "12%",
    "type": "18%",
    "document": "20%",
    "page": "8%",
    "score": "10%",
    "text": "32%",
}


# --------------------------------------------------------------------------- #
# Ask
# --------------------------------------------------------------------------- #


def _ask(question: str, doc_ids: list[str], mode: str, top_k: int) -> Iterator[tuple]:
    """Run the chosen pipelines one after the other and show the text as it arrives.

    Every item has one value for each output of the page: the two answers, then the
    chunks, the pictures, the tables and the debug record.
    """
    if problem := _problem(question):
        yield problem, "", [], [], "", {}
        return
    answers = {"multimodal": "_Not asked._", "baseline": "_Not asked._"}
    answers |= dict.fromkeys(MODES[mode], "_Waiting…_")
    payloads: dict[str, AnswerPayload] = {}
    yield *answers.values(), [], [], "", {}
    for name in MODES[mode]:
        for text, payload in query_stream(
            question, mode=name, doc_ids=doc_ids or None, top_k=int(top_k)
        ):
            if payload is None:
                answers[name] = text
                yield *answers.values(), *[gr.skip()] * 4
            else:
                payloads[name] = payload
                answers[name] = _answer_markdown(payload)
                yield *answers.values(), *_details(payloads)


def _problem(question: str) -> str | None:
    if not question.strip():
        return "Write a question first."
    if not list_documents():
        return _index_state()
    return embedding_mismatch()


def _answer_markdown(payload: AnswerPayload) -> str:
    """The answer, the citation check and the pages that the search found."""
    pages: dict[str, set[int]] = {}
    for e in payload.evidence:
        pages.setdefault(e.chunk.doc_id, set()).add(e.chunk.page_num)
    lines = [payload.answer, "", "---"]
    if check := payload.debug.get("citation_check"):
        lines.append(
            f"Citations that name a retrieved page: {check['valid_count']} of "
            f"{len(check['cited'])}. "
            f"Pictures sent to the model: {payload.debug['images_attached']}."
        )
    lines += ["", "Retrieved pages:"]
    lines += [f"- `{d}`: {', '.join(map(str, sorted(p)))}" for d, p in pages.items()]
    return "\n".join(lines)


def _details(payloads: dict[str, AnswerPayload]) -> tuple:
    chunks = [
        [
            name,
            e.chunk.element_type,
            e.chunk.doc_id,
            e.chunk.page_num,
            "page text" if e.score is None else f"{e.score:.3f}",
            " ".join(e.chunk.text.split())[:160],
        ]
        for name, payload in payloads.items()
        for e in payload.evidence
    ]
    evidence = payloads["multimodal"].evidence if "multimodal" in payloads else []
    pictures = [
        (path, f"{e.chunk.doc_id}, p.{e.chunk.page_num}, {e.chunk.element_type}")
        for e, path in select_images(evidence)
    ]
    tables = "\n\n".join(
        f"#### {e.chunk.doc_id}, p.{e.chunk.page_num}\n\n"
        f"{e.chunk.extra.get('caption', '')}\n\n{e.chunk.table_markdown or ''}"
        for e in evidence
        if e.chunk.element_type == "table_chunk"
    )
    debug = {name: payload.debug for name, payload in payloads.items()}
    return chunks, pictures, tables or "_No table was retrieved._", debug


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #


def _index_state() -> str:
    if message := embedding_mismatch():
        return message
    count = len(list_documents())
    if not count:
        return "The index is empty. Upload a PDF, or put PDFs in `corpus/` and rebuild."
    return f"Documents in the index: {count}."


def _document_choices() -> gr.CheckboxGroup:
    choices = [
        (f"{d.title} ({d.page_count} pages, {d.chunk_count} chunks)", d.doc_id)
        for d in list_documents()
    ]
    return gr.CheckboxGroup(
        choices=choices, value=[doc_id for _name, doc_id in choices]
    )


def _upload(paths: list[str] | None) -> Iterator[tuple]:
    """Copy the PDFs to corpus/uploads/ and index them. Same file name: replace."""
    failed: list[str] = []
    for path in map(Path, paths or []):
        yield f"Reading {path.name}…", gr.skip()
        try:
            target = UPLOAD_DIR / path.name
            shutil.copy2(path, target)
            ingest_single_pdf(target)
        except Exception as e:
            logger.exception("Could not index %s", path.name)
            failed.append(f"{path.name} failed: {e}")
    yield " ".join([*failed, _index_state()]), _document_choices()


def _rebuild() -> Iterator[tuple]:
    yield "Reading every PDF in `corpus/`. This takes minutes.", gr.skip()
    try:
        report = rebuild_index()
    except Exception as e:
        logger.exception("Rebuild failed")
        yield f"The rebuild failed: {e}", gr.skip()
        return
    yield (
        f"{len(report.documents)} documents, {report.multimodal_chunks} multimodal chunks, "
        f"{report.baseline_chunks} baseline chunks in {report.elapsed_seconds:.0f} s.",
        _document_choices(),
    )


# --------------------------------------------------------------------------- #
# The page
# --------------------------------------------------------------------------- #


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="PDF RAG with and without vision") as page:
        gr.Markdown(
            "# PDF RAG with and without vision\n"
            "**Multimodal** searches typed chunks and sends the model up to three "
            "pictures of figures, tables or pages. **Baseline** sends plain page text."
        )
        if not SETTINGS.openai_api_key:
            gr.Markdown(
                "**Offline mode.** `OPENAI_API_KEY` is not set. The search compares "
                "words only, and the page shows the best chunk instead of an answer."
            )
        status = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                question = gr.Textbox(label="Question", lines=3)
                ask = gr.Button("Ask", variant="primary")
                mode = gr.Radio(list(MODES), value="Side by side", label="Pipeline")
                samples = gr.Radio(SAMPLE_QUESTIONS, label="Sample questions")
                documents = gr.CheckboxGroup(label="Search in these documents")
                top_k = gr.Slider(1, 12, value=6, step=1, label="Chunks to search for")
                with gr.Accordion("Add documents", open=False):
                    files = gr.File(
                        label="PDF files", file_count="multiple", file_types=[".pdf"]
                    )
                    upload = gr.Button("Add to the index")
                    rebuild = gr.Button("Rebuild the index from corpus/")

            with gr.Column(scale=3), gr.Tabs():
                with gr.Tab("Answers"):
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### Multimodal")
                            multimodal = gr.Markdown()
                        with gr.Column():
                            gr.Markdown("### Baseline (text only)")
                            baseline = gr.Markdown()
                    pictures = gr.Gallery(
                        label="Pictures for the multimodal answer",
                        columns=3,
                        height="auto",
                        object_fit="contain",
                    )
                with gr.Tab("Retrieved chunks"):
                    chunks = gr.Dataframe(
                        headers=list(CHUNK_COLUMNS),
                        column_widths=list(CHUNK_COLUMNS.values()),
                        interactive=False,
                        wrap=True,
                        max_height=900,
                    )
                with gr.Tab("Retrieved tables"):
                    tables = gr.Markdown()
                with gr.Tab("Debug"):
                    debug = gr.JSON()

        page.load(
            lambda: (_index_state(), _document_choices()), None, [status, documents]
        )
        samples.change(lambda sample: sample or "", samples, question)
        ask.click(
            _ask,
            [question, documents, mode, top_k],
            [multimodal, baseline, chunks, pictures, tables, debug],
        )
        upload.click(_upload, files, [status, documents])
        rebuild.click(_rebuild, None, [status, documents])
    return page


def main() -> None:
    build_ui().launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        show_error=True,
    )
