"""Run the benchmark questions of the manifest in both modes and write a report.

For each question the report tells
- which kind the router chose, and whether a chunk of the expected type was found,
- whether the answer has citations, and whether every cited page was retrieved,
- whether the model refused to answer,
- with ``--judge``: which of the two answers a model prefers.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from ..answer import check_citations
from ..config import SETTINGS
from ..corpus import DEFAULT_MANIFEST
from ..corpus import load_manifest as load_corpus_manifest
from ..embeddings import embedding_name
from ..ingest import load_manifest as load_doc_manifest
from ..pipeline import query
from ..retrieve import infer_query_kind
from ..schema import AnswerPayload
from .extraction import ExtractionStats, compute_extraction_stats
from .judge import Verdict, judge_pair

logger = logging.getLogger(__name__)

_REFUSAL = re.compile(r"insufficient|not enough evidence|cannot.*answer", re.IGNORECASE)

# The label of a benchmark question. The router has its own, longer word lists.
_EXPECTS_TABLE = re.compile(
    r"\b(tables?|columns?|rows?|cells?|values?|scores?|parameters?|attainment|"
    r"labour-market)\b",
    re.IGNORECASE,
)
_EXPECTS_FIGURE = re.compile(
    r"\b(charts?|figures?|fig|diagrams?|plots?|graphs?|architecture|visual|legend|axis|"
    r"trends?|gap)\b",
    re.IGNORECASE,
)


@dataclass
class ModeResult:
    """What one answer in one mode looks like."""

    evidence_types: list[str]
    evidence_pages: list[int]
    cited_pages: list[int]
    citations_ok: bool | None  # every cited page was retrieved; None without citations
    refused: bool
    answer_chars: int
    seconds: float


@dataclass
class QuestionResult:
    filename: str
    doc_id: str | None
    question: str
    expected_kind: str
    routed_kind: str
    # Only for the multimodal index: baseline chunks have no types.
    found_expected_type: bool | None = None
    multimodal: ModeResult | None = None
    baseline: ModeResult | None = None
    verdict: dict | None = None
    error: str | None = None


@dataclass
class EvalReport:
    started_at: str
    settings: dict
    extraction: list[ExtractionStats]
    questions: list[QuestionResult]
    aggregates: dict
    elapsed_seconds: float


# --------------------------------------------------------------------------- #
# One question
# --------------------------------------------------------------------------- #


def expected_kind(question: str) -> str:
    """The kind of evidence that the words of a benchmark question ask for."""
    table = bool(_EXPECTS_TABLE.search(question))
    figure = bool(_EXPECTS_FIGURE.search(question))
    if table and figure:
        return "mixed"
    return "table" if table else "figure" if figure else "text"


def evaluate_question(
    filename: str, doc_id: str | None, question: str, *, top_k: int, use_judge: bool
) -> QuestionResult:
    result = QuestionResult(
        filename=filename,
        doc_id=doc_id,
        question=question,
        expected_kind=expected_kind(question),
        routed_kind=infer_query_kind(question),
    )
    if not doc_id:
        result.error = "not in the index"
        return result
    try:
        multimodal, result.multimodal = _run(question, "multimodal", doc_id, top_k)
        baseline, result.baseline = _run(question, "baseline", doc_id, top_k)
    except Exception as e:
        logger.exception("Question failed: %s", question)
        result.error = str(e)
        return result

    wanted = {
        "table": {"table_chunk"},
        "figure": {"figure_chunk"},
        "mixed": {"table_chunk", "figure_chunk"},
        "text": {"section_chunk"},
    }[result.expected_kind]
    result.found_expected_type = bool(wanted & set(result.multimodal.evidence_types))
    if use_judge and (verdict := judge_pair(question, multimodal, baseline)):
        result.verdict = verdict.model_dump()
    return result


def _run(
    question: str, mode: str, doc_id: str, top_k: int
) -> tuple[AnswerPayload, ModeResult]:
    t0 = time.time()
    payload = query(question, mode=mode, doc_ids=[doc_id], top_k=top_k)
    seconds = round(time.time() - t0, 2)
    check = check_citations(payload.answer, payload.evidence)
    return payload, ModeResult(
        evidence_types=[e.chunk.element_type for e in payload.evidence],
        evidence_pages=sorted({e.chunk.page_num for e in payload.evidence}),
        cited_pages=sorted({c["page_num"] for c in check["cited"]}),
        citations_ok=check["invalid_count"] == 0 if check["cited"] else None,
        refused=bool(_REFUSAL.search(payload.answer)),
        answer_chars=len(payload.answer),
        seconds=seconds,
    )


# --------------------------------------------------------------------------- #
# All questions
# --------------------------------------------------------------------------- #


def run_eval(
    corpus_manifest_path: Path = DEFAULT_MANIFEST,
    only_filenames: list[str] | None = None,
    max_questions_per_doc: int | None = None,
    top_k: int = 6,
    use_judge: bool = False,
) -> EvalReport:
    t0 = time.time()
    corpus_manifest = load_corpus_manifest(corpus_manifest_path)
    documents = [
        d
        for d in corpus_manifest["documents"]
        if not only_filenames or d["filename"] in only_filenames
    ]
    extraction = compute_extraction_stats(documents, load_doc_manifest())

    questions: list[QuestionResult] = []
    for document, stats in zip(documents, extraction, strict=True):
        for question in document["benchmark_questions"][:max_questions_per_doc]:
            logger.info("%s: %s", stats.filename, question)
            questions.append(
                evaluate_question(
                    stats.filename,
                    stats.doc_id,
                    question,
                    top_k=top_k,
                    use_judge=use_judge,
                )
            )

    return EvalReport(
        started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        settings={
            "embeddings": embedding_name(),
            "answer_model": SETTINGS.answer_model
            if SETTINGS.openai_api_key
            else "none (offline)",
            "top_k": top_k,
            "judge": use_judge,
        },
        extraction=extraction,
        questions=questions,
        aggregates=aggregate(questions),
        elapsed_seconds=round(time.time() - t0, 2),
    )


def aggregate(results: list[QuestionResult]) -> dict:
    done = [r for r in results if not r.error]
    summary: dict = {"questions": len(done), "errors": len(results) - len(done)}
    if not done:
        return summary
    summary["routed_as_expected"] = _mean(
        r.routed_kind == r.expected_kind for r in done
    )
    summary["found_expected_type"] = _mean(r.found_expected_type for r in done)
    for mode in ("multimodal", "baseline"):
        answers: list[ModeResult] = [getattr(r, mode) for r in done]
        summary[mode] = {
            "with_citation": _mean(bool(a.cited_pages) for a in answers),
            "citations_ok": _mean(a.citations_ok for a in answers),
            "refused": _mean(a.refused for a in answers),
            "answer_chars": _mean(a.answer_chars for a in answers),
            "seconds": _mean(a.seconds for a in answers),
        }
    if verdicts := [Verdict(**r.verdict) for r in done if r.verdict]:
        summary["judge"] = {
            "questions": len(verdicts),
            "wins": dict(Counter(v.winner for v in verdicts)),
            "multimodal_score": _mean(v.multimodal_score for v in verdicts),
            "baseline_score": _mean(v.baseline_score for v in verdicts),
        }
    return summary


def _mean(values: Iterable[float | None]) -> float | None:
    known = [float(v) for v in values if v is not None]
    return round(statistics.mean(known), 3) if known else None


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def write_reports(report: EvalReport, json_path: Path, md_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: EvalReport) -> str:
    lines = [
        f"# Evaluation {report.started_at}",
        "",
        "```json",
        json.dumps({**report.settings, **report.aggregates}, indent=2),
        "```",
        "",
        "## Questions",
        "",
        "Multimodal / baseline. A dash means: the answer has no citation.",
        "",
        "| document | question | expected | routed | type found | citations ok | refused | judge |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines += [_question_row(q) for q in report.questions]
    lines += [
        "",
        "## Chunks per document",
        "",
        "| document | pages | section | table | figure | caption | page | note |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    lines += [_extraction_row(x) for x in report.extraction]
    return "\n".join(lines) + "\n"


def _question_row(q: QuestionResult) -> str:
    cells = [q.filename, q.question.replace("|", "\\|"), q.expected_kind, q.routed_kind]
    if q.error or not (q.multimodal and q.baseline):
        return "| " + " | ".join([*cells, f"error: {q.error}", "", "", ""]) + " |"
    cells += [
        _yes_no(q.found_expected_type),
        f"{_yes_no(q.multimodal.citations_ok)} / {_yes_no(q.baseline.citations_ok)}",
        f"{_yes_no(q.multimodal.refused)} / {_yes_no(q.baseline.refused)}",
        q.verdict["winner"] if q.verdict else "",
    ]
    return "| " + " | ".join(cells) + " |"


def _extraction_row(x: ExtractionStats) -> str:
    types = ("section", "table", "figure", "caption", "page_fallback")
    counts = [str(x.chunk_types.get(f"{t}_chunk", 0)) for t in types]
    return "| " + " | ".join([x.filename, str(x.page_count), *counts, x.note]) + " |"


def _yes_no(flag: bool | None) -> str:
    return "-" if flag is None else "yes" if flag else "no"
