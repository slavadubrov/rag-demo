"""Every number of the evaluation must be able to be bad."""

from __future__ import annotations

import json

import pytest

from rag_demo.eval import render_markdown, retrieval_eval, run_eval, write_reports
from rag_demo.eval.judge import Verdict
from rag_demo.schema import AnswerPayload


@pytest.fixture
def manifest(tmp_path):
    """Two documents. The second one is not in the index."""
    path = tmp_path / "manifest.json"
    documents = [
        {
            "filename": "nets.pdf",
            "benchmark_questions": [
                "What does the figure show?",
                "How many parameters are in the table?",
            ],
        },
        {"filename": "absent.pdf", "benchmark_questions": ["What is missing?"]},
    ]
    path.write_text(json.dumps({"documents": documents}))
    return path


def answers(monkeypatch, by_mode: dict[str, str]) -> None:
    """Keep the retrieval, replace the text of the answer."""
    real = retrieval_eval.query

    def query(question, mode, doc_ids, top_k) -> AnswerPayload:
        payload = real(question, mode=mode, doc_ids=doc_ids, top_k=top_k)
        return payload.model_copy(update={"answer": by_mode[mode]})

    monkeypatch.setattr(retrieval_eval, "query", query)


def test_wrong_and_missing_citations_are_counted(small_index, manifest, monkeypatch):
    answers(
        monkeypatch,
        {
            "multimodal": f"Two networks [{small_index}, p.1]. More [{small_index}, p.9].",
            "baseline": "Evidence is insufficient. The top 5 error is on page 1.",
        },
    )
    report = run_eval(manifest)
    first = report.questions[0]
    assert first.multimodal.cited_pages == [1, 9]
    assert first.multimodal.citations_ok is False
    assert first.baseline.cited_pages == []
    assert first.baseline.citations_ok is None
    assert report.aggregates["multimodal"]["with_citation"] == 1
    assert report.aggregates["multimodal"]["citations_ok"] == 0
    assert report.aggregates["baseline"]["with_citation"] == 0
    assert report.aggregates["baseline"]["refused"] == 1


def test_a_chunk_of_the_expected_type_can_be_missing(small_index, manifest):
    all_chunks = run_eval(manifest, only_filenames=["nets.pdf"])
    assert [q.found_expected_type for q in all_chunks.questions] == [True, True]
    best_chunk = run_eval(manifest, only_filenames=["nets.pdf"], top_k=1)
    assert False in [q.found_expected_type for q in best_chunk.questions]


def test_a_document_without_index_is_an_error_row(small_index, manifest, tmp_path):
    report = run_eval(manifest, max_questions_per_doc=1)
    assert report.aggregates["questions"] == 1
    assert report.aggregates["errors"] == 1
    text = render_markdown(report)
    assert (
        "| absent.pdf | What is missing? | text | text | error: not in the index"
        in text
    )
    assert "| nets.pdf | 2 | 4 | 1 | 1 | 2 | 2 |  |" in text
    write_reports(report, tmp_path / "out/eval.json", tmp_path / "out/eval.md")
    assert json.loads((tmp_path / "out/eval.json").read_text())["questions"]


def test_judge_verdicts_are_counted(small_index, manifest, monkeypatch):
    verdict = Verdict(multimodal_score=2, baseline_score=4, winner="baseline")
    monkeypatch.setattr(retrieval_eval, "judge_pair", lambda *pair: verdict)
    report = run_eval(manifest, only_filenames=["nets.pdf"], use_judge=True)
    assert report.aggregates["judge"] == {
        "questions": 2,
        "wins": {"baseline": 2},
        "multimodal_score": 2.0,
        "baseline_score": 4.0,
    }
