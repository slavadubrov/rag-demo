"""Turn PDFs into chunks: typed chunks for the multimodal index, page text for the baseline.

- ``ingest_one`` renders the pages with PyMuPDF and parses the PDF with Docling.
- ``chunk_document`` makes section, table, figure, caption and page chunks from the
  parsed document.
- ``baseline_chunks_from_pdf`` cuts the plain page text into pieces of about 1,000
  characters. It does not use Docling.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path

import fitz  # PyMuPDF
from docling_core.types.doc import (
    DocItem,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
)

from .config import (
    CHUNKS_DIR,
    CROP_IMAGE_DIR,
    DOCLING_DIR,
    MANIFEST_PATH,
    PAGE_IMAGE_DIR,
    SETTINGS,
)
from .schema import BBox, Chunk, DocumentSummary, ElementType

logger = logging.getLogger(__name__)

SECTION_CHUNK_CHARS = 900
BASELINE_CHUNK_CHARS = 1000
PAGE_TEXT_CHARS = 4000

# --------------------------------------------------------------------------- #
# From the PDF file to page pictures and a Docling document
# --------------------------------------------------------------------------- #


def _doc_id(pdf_path: Path) -> str:
    """File name plus a short hash of the content: a changed file gets a new id."""
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:8]
    return f"{pdf_path.stem.replace(' ', '_').lower()}_{digest}"


def _render_pages(pdf_path: Path, doc_id: str, dpi: int, max_pages: int) -> list[str]:
    """Save each page as a PNG and return the paths in page order."""
    out_dir = PAGE_IMAGE_DIR / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    with fitz.open(pdf_path) as doc:
        zoom = fitz.Matrix(dpi / 72, dpi / 72)
        for i in range(min(doc.page_count, max_pages)):
            out = out_dir / f"page_{i + 1:04d}.png"
            doc.load_page(i).get_pixmap(matrix=zoom, alpha=False).save(str(out))
            paths.append(str(out))
    return paths


@functools.cache  # loading the models takes seconds; one converter serves all PDFs
def _converter():
    # Docling imports Torch. Import it here, so that a question does not wait for it.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        generate_picture_images=True,
        generate_page_images=True,  # TableItem.get_image() cuts the table out of the page
        # The default is 72 DPI. The numbers on a small chart are not readable there.
        images_scale=SETTINGS.page_render_dpi / 72,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def _docling_parse(pdf_path: Path, max_pages: int) -> DoclingDocument:
    doc = _converter().convert(str(pdf_path), page_range=(1, max_pages)).document
    _keep_only_crops(doc)
    return doc


def _keep_only_crops(doc: DoclingDocument) -> None:
    """Give every table its picture, then drop the page pictures.

    Docling makes pictures of the figures, but not of the tables. The page pictures
    exist in data/pages already; here they would only make the saved JSON larger.
    """
    for table in doc.tables:
        picture = table.get_image(doc)
        if picture is not None:
            table.image = ImageRef.from_pil(picture, dpi=SETTINGS.page_render_dpi)
    for page in doc.pages.values():
        page.image = None


def _save_docling(doc: DoclingDocument, doc_id: str) -> Path:
    out = DOCLING_DIR / f"{doc_id}.json"
    out.write_text(json.dumps(doc.export_to_dict(), default=str), encoding="utf-8")
    return out


def load_docling(doc_id: str) -> DoclingDocument:
    raw = (DOCLING_DIR / f"{doc_id}.json").read_text(encoding="utf-8")
    return DoclingDocument.model_validate_json(raw)


def _title_from_docling(doc: DoclingDocument, fallback: str) -> str:
    for item, _level in doc.iterate_items():
        if (
            isinstance(item, TextItem)
            and item.label in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER)
            and item.text.strip()
        ):
            return item.text.strip()[:200]
    return fallback


# --------------------------------------------------------------------------- #
# Typed chunks
# --------------------------------------------------------------------------- #


def chunk_document(
    doc: DoclingDocument, doc_id: str, page_image_paths: list[str]
) -> list[Chunk]:
    """Cut a Docling document into chunks of five types.

    - ``section_chunk``: text under one heading, about 900 characters, one page
    - ``table_chunk``: caption and Markdown, with a picture of the table
    - ``figure_chunk``: the caption, with a picture of the figure
    - ``caption_chunk``: the caption of a figure once more, so that a question about
      tables can find it, and captions that belong to nothing
    - ``page_fallback_chunk``: the text of a whole page
    """
    return _Chunker(doc, doc_id, page_image_paths).run()


class _Chunker:
    """Walks through a Docling document and collects the chunks in reading order."""

    def __init__(self, doc: DoclingDocument, doc_id: str, page_image_paths: list[str]):
        self.doc = doc
        self.doc_id = doc_id
        self.page_image_paths = page_image_paths
        self.chunks: list[Chunk] = []
        self.count: Counter[str] = Counter()
        self.headings: list[tuple[int, str]] = []  # (level, text), outermost first
        self.buffer: list[str] = []
        self.buffer_page: int | None = None
        # The chunk of the figure or table contains these captions already.
        self.used_captions = {
            ref.cref for item in [*doc.pictures, *doc.tables] for ref in item.captions
        }

    def run(self) -> list[Chunk]:
        for item, _level in self.doc.iterate_items():
            # A heading is also a TextItem, so it comes first.
            if isinstance(item, SectionHeaderItem):
                self.heading(item)
            elif isinstance(item, TableItem):
                self.table(item)
            elif isinstance(item, PictureItem):
                self.figure(item)
            elif isinstance(item, TextItem) and item.text.strip():
                self.text(item)
        self.flush()
        self.page_texts()
        return self.chunks

    def heading(self, item: SectionHeaderItem) -> None:
        self.flush()
        while self.headings and self.headings[-1][0] >= item.level:
            self.headings.pop()
        if item.text.strip():
            self.headings.append((item.level, item.text.strip()))

    def table(self, item: TableItem) -> None:
        self.flush()
        caption = item.caption_text(self.doc).strip()
        markdown = _table_markdown(item, self.doc)
        page = _page_no(item)
        text = f"Table caption: {caption}\n\n{markdown}" if caption else markdown
        self.add(
            "tbl",
            "table_chunk",
            text.strip() or f"[Table on page {page}]",
            page,
            bbox=_bbox(item, self.doc),
            table_markdown=markdown or None,
            crop_ref=self.save_crop(item, f"table_{self.count['tbl'] + 1:05d}"),
            extra={"caption": caption},
        )

    def figure(self, item: PictureItem) -> None:
        self.flush()
        caption = item.caption_text(self.doc).strip()
        page = _page_no(item)
        crop = self.save_crop(item, f"figure_{self.count['fig'] + 1:05d}")
        figure = self.add(
            "fig",
            "figure_chunk",
            caption or f"[Figure on page {page}]",
            page,
            bbox=_bbox(item, self.doc),
            crop_ref=crop,
            extra={"caption": caption},
        )
        if caption:
            self.add(
                "cap",
                "caption_chunk",
                caption,
                page,
                parent_id=figure.chunk_id,
                crop_ref=crop,
            )

    def text(self, item: TextItem) -> None:
        text, page = item.text.strip(), _page_no(item)
        if item.label == DocItemLabel.CAPTION:
            if item.self_ref not in self.used_captions:
                self.add("cap", "caption_chunk", text, page or self.buffer_page)
            return
        if item.label in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
            return
        if page and self.buffer_page and page != self.buffer_page:
            self.flush()
        self.buffer.append(text)
        self.buffer_page = page or self.buffer_page
        if sum(map(len, self.buffer)) >= SECTION_CHUNK_CHARS:
            self.flush()

    def flush(self) -> None:
        """Make a section chunk from the collected text."""
        if self.buffer and self.buffer_page:
            self.add("sec", "section_chunk", " ".join(self.buffer), self.buffer_page)
        self.buffer, self.buffer_page = [], None

    def page_texts(self) -> None:
        """One chunk with the text of each page: it shows the model what surrounds a hit."""
        skip = (
            DocItemLabel.PAGE_HEADER,
            DocItemLabel.PAGE_FOOTER,
            DocItemLabel.FOOTNOTE,
        )
        pages: dict[int, list[str]] = defaultdict(list)
        for item, _level in self.doc.iterate_items():
            page = _page_no(item)
            if isinstance(item, TextItem) and item.label not in skip and page:
                pages[page].append(item.text.strip())
        self.headings = []  # a page is not part of one section
        for page, texts in sorted(pages.items()):
            text = "\n".join(t for t in texts if t)[:PAGE_TEXT_CHARS]
            if text:
                self.add("pg", "page_fallback_chunk", text, page, number=page)

    def add(
        self,
        prefix: str,
        element_type: ElementType,
        text: str,
        page: int | None,
        number: int | None = None,
        **fields,
    ) -> Chunk:
        self.count[prefix] += 1
        chunk = Chunk(
            chunk_id=f"{self.doc_id}::{prefix}::{number or self.count[prefix]:05d}",
            doc_id=self.doc_id,
            page_num=page or 1,
            element_type=element_type,
            text=text,
            section_path=[heading for _level, heading in self.headings],
            image_ref=self.page_image(page),
            **fields,
        )
        self.chunks.append(chunk)
        return chunk

    def page_image(self, page: int | None) -> str | None:
        if page and page <= len(self.page_image_paths):
            return self.page_image_paths[page - 1]
        return None

    def save_crop(self, item: TableItem | PictureItem, name: str) -> str | None:
        """Save the picture of a figure or table as data/crops/<doc_id>/<name>.png."""
        picture = item.image.pil_image if item.image else None
        if picture is None:
            return None
        out = CROP_IMAGE_DIR / self.doc_id / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        picture.save(out)
        return str(out)


def _table_markdown(item: TableItem, doc: DoclingDocument) -> str:
    """One table that Docling cannot export must not stop the ingestion."""
    try:
        return item.export_to_markdown(doc=doc)
    except Exception:
        logger.exception("Could not export a table")
        return ""


def _page_no(item) -> int | None:
    return item.prov[0].page_no if isinstance(item, DocItem) and item.prov else None


def _bbox(item: DocItem, doc: DoclingDocument) -> BBox | None:
    if not item.prov:
        return None
    page = doc.pages[item.prov[0].page_no]
    box = item.prov[0].bbox.to_top_left_origin(page.size.height)
    return BBox(left=box.l, top=box.t, right=box.r, bottom=box.b)


# --------------------------------------------------------------------------- #
# Baseline chunks: plain page text, no Docling
# --------------------------------------------------------------------------- #


def baseline_chunks_from_pdf(
    pdf_path: Path, doc_id: str, max_pages: int | None = None
) -> list[Chunk]:
    """Cut the text of each page into pieces of about 1,000 characters.

    Give ``max_pages`` the value of the multimodal index: then both read the same pages.
    """
    chunks: list[Chunk] = []
    with fitz.open(pdf_path) as doc:
        for i in range(min(doc.page_count, max_pages or doc.page_count)):
            for text in _split_at_lines(doc.load_page(i).get_text("text")):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}::base::{len(chunks) + 1:05d}",
                        doc_id=doc_id,
                        page_num=i + 1,
                        element_type="page_fallback_chunk",
                        text=text,
                        image_ref=str(
                            PAGE_IMAGE_DIR / doc_id / f"page_{i + 1:04d}.png"
                        ),
                    )
                )
    return chunks


def _split_at_lines(text: str, max_chars: int = BASELINE_CHUNK_CHARS) -> list[str]:
    """Split at line ends. PyMuPDF puts no blank line between two paragraphs."""
    pieces: list[str] = []
    lines: list[str] = []
    size = 0
    for line in text.splitlines():
        if lines and size + len(line) > max_chars:
            pieces.append("\n".join(lines))
            lines, size = [], 0
        lines.append(line)
        size += len(line) + 1  # the line end
    pieces.append("\n".join(lines))
    return [piece for piece in pieces if piece.strip()]


# --------------------------------------------------------------------------- #
# Files in data/
# --------------------------------------------------------------------------- #


def save_chunks(doc_id: str, chunks: list[Chunk]) -> Path:
    out = CHUNKS_DIR / f"{doc_id}.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")
    return out


def load_chunks(doc_id: str) -> list[Chunk]:
    path = CHUNKS_DIR / f"{doc_id}.jsonl"
    if not path.exists():
        return []
    return [
        Chunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# One PDF, or all of them
# --------------------------------------------------------------------------- #


def ingest_one(pdf_path: Path) -> tuple[DocumentSummary, list[str], DoclingDocument]:
    """Render the pages, parse the PDF, save data/docling/<doc_id>.json."""
    doc_id = _doc_id(pdf_path)
    logger.info("Ingesting %s -> %s", pdf_path.name, doc_id)
    page_images = _render_pages(
        pdf_path, doc_id, SETTINGS.page_render_dpi, SETTINGS.max_pages_per_doc
    )
    doc = _docling_parse(pdf_path, SETTINGS.max_pages_per_doc)
    _save_docling(doc, doc_id)
    summary = DocumentSummary(
        doc_id=doc_id,
        title=_title_from_docling(doc, fallback=pdf_path.stem),
        pdf_path=str(pdf_path),
        page_count=len(page_images),
    )
    return summary, page_images, doc


def ingest_corpus(corpus_dir: Path) -> tuple[list[DocumentSummary], dict]:
    """Run ``ingest_one`` on every PDF below ``corpus_dir`` and write the manifest."""
    pdfs = sorted(corpus_dir.rglob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDFs in {corpus_dir}. Copy some there, or run `make download`."
        )
    summaries: list[DocumentSummary] = []
    manifest: dict[str, dict] = {}
    for pdf in pdfs:
        t0 = time.time()
        summary, page_images, _doc = ingest_one(pdf)
        summaries.append(summary)
        manifest[summary.doc_id] = {
            **summary.model_dump(),
            "page_images": page_images,
            "docling_json": str(DOCLING_DIR / f"{summary.doc_id}.json"),
            "ingested_seconds": round(time.time() - t0, 2),
        }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summaries, manifest
