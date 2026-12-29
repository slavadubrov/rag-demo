"""Shared fixtures: temporary folders, and a two-page PDF with a stand-in for Docling."""

from __future__ import annotations

import os

# rag_demo.config reads the environment once, on import. An empty key also wins over
# a key in a local .env file, so no test can reach OpenAI.
os.environ["EMBED_BACKEND"] = "hash"
os.environ["OPENAI_API_KEY"] = ""

from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)
from PIL import Image

from rag_demo import app, config, index, ingest

FOLDERS = {
    "CORPUS_DIR": "corpus",
    "UPLOAD_DIR": "corpus/uploads",
    "PAGE_IMAGE_DIR": "data/pages",
    "CROP_IMAGE_DIR": "data/crops",
    "DOCLING_DIR": "data/docling",
    "CHUNKS_DIR": "data/chunks",
    "QDRANT_DIR": "data/qdrant",
}
MODULES = (app, config, index, ingest)

PAGE = (612, 792)  # points
FIGURE_BOX = (72, 200, 272, 300)
TABLE_BOX = (72, 200, 372, 260)
FIGURE_CAPTION = "Figure 1. Training error of two networks."
TABLE_CAPTION = "Table 1. Parameters and depth of the networks."


@pytest.fixture
def folders(monkeypatch, tmp_path: Path):
    """Point every folder of the project at a temporary folder."""
    for name, folder in FOLDERS.items():
        path = tmp_path / folder
        path.mkdir(parents=True, exist_ok=True)
        for module in MODULES:
            monkeypatch.setattr(module, name, path, raising=False)
    for module in MODULES:
        monkeypatch.setattr(
            module, "MANIFEST_PATH", tmp_path / "data/manifest.json", raising=False
        )
    index.reset_client()
    yield tmp_path
    index.reset_client()


@pytest.fixture
def docling(monkeypatch):
    """Replace the Docling models: every PDF becomes the document of ``small_document``."""
    converter = SimpleNamespace(
        convert=lambda path, page_range: SimpleNamespace(document=small_document())
    )
    monkeypatch.setattr(ingest, "_converter", lambda: converter)


@pytest.fixture
def small_index(folders, docling):
    """An index of one PDF. Returns its document id."""
    write_pdf(folders / "corpus" / "nets.pdf")
    return index.rebuild_index().documents[0].doc_id


def write_pdf(path: Path, first_line: str = "Residual networks") -> Path:
    with fitz.open() as pdf:
        for text in (
            f"{first_line}\nShortcut connections ease the training.\n{FIGURE_CAPTION}",
            f"Experiments\nWe count parameters.\n{TABLE_CAPTION}\nnet-20 0.27\nnet-56 0.85",
        ):
            pdf.new_page(width=PAGE[0], height=PAGE[1]).insert_text((72, 100), text)
        pdf.save(path)
    return path


def small_document() -> DoclingDocument:
    """Page 1: heading, text, a red figure. Page 2: heading, text, a blue table, a stray caption."""
    dpi = config.SETTINGS.page_render_dpi
    doc = DoclingDocument(name="nets")
    for number, box, colour in ((1, FIGURE_BOX, "red"), (2, TABLE_BOX, "blue")):
        page = Image.new("RGB", _pixels((0, 0, *PAGE), dpi)[2:], "white")
        page.paste(colour, _pixels(box, dpi))
        doc.add_page(
            page_no=number,
            size=Size(width=PAGE[0], height=PAGE[1]),
            image=ImageRef.from_pil(page, dpi=dpi),
        )

    doc.add_heading("1. Residual networks", prov=_place(1))
    doc.add_text(
        DocItemLabel.TEXT, "Shortcut connections ease the training.", prov=_place(1)
    )
    caption = doc.add_text(DocItemLabel.CAPTION, FIGURE_CAPTION, prov=_place(1))
    figure = Image.new("RGB", _pixels(FIGURE_BOX, dpi)[2:], "red")
    doc.add_picture(
        caption=caption,
        image=ImageRef.from_pil(figure, dpi=dpi),
        prov=_place(1, FIGURE_BOX),
    )
    doc.add_text(DocItemLabel.TEXT, "The text runs over the page end,", prov=_place(1))
    doc.add_text(DocItemLabel.TEXT, "and goes on here.", prov=_place(2))
    doc.add_heading("2. Experiments", prov=_place(2))
    doc.add_text(DocItemLabel.TEXT, "We count parameters.", prov=_place(2))
    caption = doc.add_text(DocItemLabel.CAPTION, TABLE_CAPTION, prov=_place(2))
    doc.add_table(
        data=_table(
            [["network", "parameters"], ["net-20", "0.27"], ["net-56", "0.85"]]
        ),
        caption=caption,
        prov=_place(2, TABLE_BOX),
    )
    doc.add_text(DocItemLabel.CAPTION, "A caption without a figure.", prov=_place(2))
    return doc


def _place(page: int, box: tuple = (72, 100, 540, 120)) -> ProvenanceItem:
    left, top, right, bottom = box
    return ProvenanceItem(
        page_no=page,
        bbox=BoundingBox(
            l=left, t=top, r=right, b=bottom, coord_origin=CoordOrigin.TOPLEFT
        ),
        charspan=(0, 0),
    )


def _pixels(box: tuple, dpi: int) -> tuple[int, int, int, int]:
    left, top, right, bottom = (round(v * dpi / 72) for v in box)
    return left, top, right, bottom


def _table(rows: list[list[str]]) -> TableData:
    return TableData(
        num_rows=len(rows),
        num_cols=len(rows[0]),
        table_cells=[
            TableCell(
                text=text,
                start_row_offset_idx=r,
                end_row_offset_idx=r + 1,
                start_col_offset_idx=c,
                end_col_offset_idx=c + 1,
                column_header=r == 0,
            )
            for r, row in enumerate(rows)
            for c, text in enumerate(row)
        ],
    )
