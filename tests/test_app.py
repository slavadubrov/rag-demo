"""The functions behind the buttons of the page."""

from __future__ import annotations

from rag_demo import app
from rag_demo.index import list_documents

from .conftest import write_pdf


def test_the_page_builds(folders):
    assert app.build_ui().title == "PDF RAG with and without vision"


def test_both_answers_and_their_details(small_index):
    steps = list(app._ask("What does the figure show?", [], "Side by side", 6))
    assert {len(step) for step in steps} == {6}
    multimodal, baseline, chunks, pictures, tables, debug = steps[-1]
    assert "OFFLINE MODE" in multimodal and "OFFLINE MODE" in baseline
    assert f"`{small_index}`: 1, 2" in multimodal
    assert {row[0] for row in chunks} == {"multimodal", "baseline"}
    assert "figure_00001.png" in pictures[0][0]
    assert "No table was retrieved" in tables
    assert debug["multimodal"]["kind"] == "figure"


def test_questions_that_cannot_be_asked(folders):
    ((first, *_rest),) = app._ask("  ", [], "Side by side", 6)
    assert first == "Write a question first."
    ((first, *_rest),) = app._ask("Why?", [], "Side by side", 6)
    assert first.startswith("The index is empty.")


def test_upload_replaces_a_file_with_the_same_name(small_index, tmp_path):
    source = write_pdf(tmp_path / "paper.pdf", "First edition")
    status, _choices = list(app._upload([str(source)]))[-1]
    assert status == "Documents in the index: 2."
    write_pdf(source, "Second edition")
    status, _choices = list(app._upload([str(source)]))[-1]
    assert status == "Documents in the index: 2."
    assert (app.UPLOAD_DIR / "paper.pdf").read_bytes() == source.read_bytes()


def test_one_bad_file_does_not_stop_the_others(small_index, tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_text("no PDF")
    good = write_pdf(tmp_path / "good.pdf")
    status, choices = list(app._upload([str(bad), str(good)]))[-1]
    assert status.startswith("bad.pdf failed:")
    assert len(list_documents()) == len(choices.choices) == 2


def test_rebuild_reports_the_result_or_the_reason(folders, docling):
    status, _choices = list(app._rebuild())[-1]
    assert "No PDFs in" in status
    write_pdf(folders / "corpus" / "nets.pdf")
    status, choices = list(app._rebuild())[-1]
    assert status.startswith("1 documents, 10 multimodal chunks, 2 baseline chunks")
    assert isinstance(choices, app.gr.CheckboxGroup)
