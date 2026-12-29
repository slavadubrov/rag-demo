"""From a PDF to chunks. The Docling models are replaced, see conftest.py."""

from __future__ import annotations

import pytest
from docling.datamodel.base_models import InputFormat
from PIL import Image

from rag_demo.config import SETTINGS
from rag_demo.ingest import (
    _converter,
    _split_at_lines,
    baseline_chunks_from_pdf,
    chunk_document,
    ingest_corpus,
    ingest_one,
    load_docling,
)

from .conftest import FIGURE_BOX, FIGURE_CAPTION, TABLE_BOX, TABLE_CAPTION, write_pdf


@pytest.fixture
def chunks(folders, docling):
    summary, pages, doc = ingest_one(write_pdf(folders / "corpus" / "nets.pdf"))
    return chunk_document(doc, summary.doc_id, pages)


def test_one_chunk_for_each_thing_on_the_page(chunks):
    assert [(c.element_type, c.page_num) for c in chunks] == [
        ("section_chunk", 1),
        ("figure_chunk", 1),
        ("caption_chunk", 1),
        ("section_chunk", 1),
        ("section_chunk", 2),
        ("section_chunk", 2),
        ("table_chunk", 2),
        ("caption_chunk", 2),
        ("page_fallback_chunk", 1),
        ("page_fallback_chunk", 2),
    ]


def test_a_caption_is_stored_with_its_figure_and_once_more(chunks):
    figure, caption = (c for c in chunks if c.text == FIGURE_CAPTION)
    assert figure.element_type == "figure_chunk"
    assert (caption.element_type, caption.parent_id, caption.crop_ref) == (
        "caption_chunk",
        figure.chunk_id,
        figure.crop_ref,
    )
    # The caption of the table is part of the table chunk only.
    assert not [c for c in chunks if c.text == TABLE_CAPTION]
    assert chunks[-3].text == "A caption without a figure."


def test_table_chunk_has_the_caption_and_the_cells(chunks):
    table = next(c for c in chunks if c.element_type == "table_chunk")
    assert table.text.startswith(f"Table caption: {TABLE_CAPTION}")
    assert "net-56" in table.table_markdown and "0.85" in table.table_markdown
    assert table.section_path == ["2. Experiments"]


@pytest.mark.parametrize(
    ("element_type", "box", "colour"),
    [("figure_chunk", FIGURE_BOX, "red"), ("table_chunk", TABLE_BOX, "blue")],
)
def test_crops_have_the_resolution_of_the_page_pictures(
    chunks, element_type, box, colour
):
    chunk = next(c for c in chunks if c.element_type == element_type)
    crop = Image.open(chunk.crop_ref)
    left, top, right, bottom = box
    scale = SETTINGS.page_render_dpi / 72
    if element_type == "table_chunk":
        assert crop.width == pytest.approx((right - left) * scale, abs=2)
        assert crop.height == pytest.approx((bottom - top) * scale, abs=2)
    middle = crop.getpixel((crop.width // 2, crop.height // 2))
    assert middle == Image.new("RGB", (1, 1), colour).getpixel((0, 0))
    assert (chunk.bbox.left, chunk.bbox.top) == (left, top)


def test_saved_document_has_the_crops_but_no_page_pictures(folders, docling):
    summary, _pages, _doc = ingest_one(write_pdf(folders / "corpus" / "nets.pdf"))
    saved = load_docling(summary.doc_id)
    assert all(page.image is None for page in saved.pages.values())
    assert saved.tables[0].image and saved.pictures[0].image


def test_a_changed_file_gets_a_new_document_id(folders, docling):
    path = folders / "corpus" / "nets.pdf"
    first = ingest_one(write_pdf(path))[0].doc_id
    assert ingest_one(path)[0].doc_id == first
    assert ingest_one(write_pdf(path, "Second edition"))[0].doc_id != first
    assert first.startswith("nets_")


def test_empty_corpus_says_what_to_do(folders):
    with pytest.raises(FileNotFoundError, match="make download"):
        ingest_corpus(folders / "corpus")


def test_baseline_reads_the_same_pages_as_the_typed_index(folders):
    path = write_pdf(folders / "corpus" / "nets.pdf")
    assert [c.page_num for c in baseline_chunks_from_pdf(path, "nets")] == [1, 2]
    capped = baseline_chunks_from_pdf(path, "nets", max_pages=1)
    assert [c.page_num for c in capped] == [1]


def test_long_page_is_split_at_line_ends():
    lines = [f"Line {i} of a page without any blank line." for i in range(80)]
    pieces = _split_at_lines("\n".join(lines))
    assert len(pieces) == 4
    assert max(map(len, pieces)) <= 1000
    assert "\n".join(pieces).splitlines() == lines


def test_docling_makes_pictures_in_the_resolution_of_the_pages():
    """The Docling default is 72 DPI: the numbers on a small chart are not readable."""
    options = _converter().format_to_options[InputFormat.PDF].pipeline_options
    assert options.images_scale == pytest.approx(SETTINGS.page_render_dpi / 72)
