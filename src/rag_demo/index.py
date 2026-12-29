"""Local Qdrant index: build it, add one PDF, search it.

The folder data/qdrant holds two collections:

- ``multimodal_chunks``: the typed chunks from Docling
- ``baseline_chunks``: pieces of plain page text, for the text-only baseline
"""

from __future__ import annotations

import atexit
import json
import logging
import shutil
import time
import uuid
from collections.abc import Sequence
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

from .config import (
    CHUNKS_DIR,
    CORPUS_DIR,
    CROP_IMAGE_DIR,
    DOCLING_DIR,
    MANIFEST_PATH,
    PAGE_IMAGE_DIR,
    QDRANT_DIR,
    SETTINGS,
)
from .embeddings import embed_query, embed_texts, embedding_name
from .ingest import (
    baseline_chunks_from_pdf,
    chunk_document,
    ingest_corpus,
    ingest_one,
    load_docling,
    load_manifest,
    save_chunks,
)
from .schema import Chunk, DocumentSummary, Evidence, IngestReport

logger = logging.getLogger(__name__)

UPSERT_BATCH = 128

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(path=str(QDRANT_DIR))
    return _client


def reset_client() -> None:
    """Close the local Qdrant client (it holds a directory lock)."""
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:
            logger.exception("Could not close the Qdrant client")
        _client = None


# Close the local Qdrant client before the interpreter starts tearing down
# modules. Without this, qdrant-client's own __del__ may fire after sys.meta_path
# is already None and log a noisy ImportError during shutdown.
atexit.register(reset_client)


def _ensure_collection(name: str, dim: int, *, recreate: bool) -> None:
    client = get_client()
    exists = client.collection_exists(name)
    if recreate and exists:
        client.delete_collection(name)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=name,
            vectors_config=rest.VectorParams(size=dim, distance=rest.Distance.COSINE),
        )


def _upsert_chunks(collection: str, chunks: list[Chunk]) -> None:
    vectors = embed_texts([c.text for c in chunks])
    points = [
        rest.PointStruct(
            id=str(uuid.uuid4()), vector=vector.tolist(), payload=c.model_dump()
        )
        for c, vector in zip(chunks, vectors, strict=True)
    ]
    for i in range(0, len(points), UPSERT_BATCH):
        get_client().upsert(collection, points=points[i : i + UPSERT_BATCH])


def _delete_by_doc_id(collection: str, doc_id: str) -> None:
    client = get_client()
    if not client.collection_exists(collection):
        return
    client.delete(
        collection_name=collection,
        points_selector=rest.FilterSelector(
            filter=rest.Filter(
                must=[
                    rest.FieldCondition(
                        key="doc_id", match=rest.MatchValue(value=doc_id)
                    )
                ]
            )
        ),
    )


def _same_pdf_path(left: str | Path | None, right: Path) -> bool:
    if not left:
        return False
    try:
        return Path(left).resolve() == right.resolve()
    except OSError:
        return Path(left) == right


def _doc_ids_for_pdf_path(manifest: dict, pdf_path: Path) -> list[str]:
    return [
        doc_id
        for doc_id, info in manifest.items()
        if _same_pdf_path(info.get("pdf_path"), pdf_path)
    ]


def _delete_local_artifacts(doc_id: str) -> None:
    shutil.rmtree(PAGE_IMAGE_DIR / doc_id, ignore_errors=True)
    shutil.rmtree(CROP_IMAGE_DIR / doc_id, ignore_errors=True)
    (DOCLING_DIR / f"{doc_id}.json").unlink(missing_ok=True)
    (CHUNKS_DIR / f"{doc_id}.jsonl").unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Build the index
# --------------------------------------------------------------------------- #


def rebuild_index() -> IngestReport:
    """Read every PDF in corpus/ and build both collections from zero."""
    t0 = time.time()
    # The index may be in use, or the key may be wrong. Fail now and not after minutes.
    get_client()
    embed_query("test")

    summaries, manifest = ingest_corpus(CORPUS_DIR)

    typed_chunks: list[Chunk] = []
    baseline_chunks: list[Chunk] = []
    for s in summaries:
        info = manifest[s.doc_id]
        chunks = chunk_document(load_docling(s.doc_id), s.doc_id, info["page_images"])
        save_chunks(s.doc_id, chunks)
        s.chunk_count = info["chunk_count"] = len(chunks)
        info["embedding"] = embedding_name()
        typed_chunks += chunks
        baseline_chunks += baseline_chunks_from_pdf(
            Path(s.pdf_path), s.doc_id, max_pages=SETTINGS.max_pages_per_doc
        )

    for collection, chunks in (
        (SETTINGS.multimodal_collection, typed_chunks),
        (SETTINGS.baseline_collection, baseline_chunks),
    ):
        _ensure_collection(collection, SETTINGS.embed_dim, recreate=True)
        _upsert_chunks(collection, chunks)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return IngestReport(
        documents=summaries,
        multimodal_chunks=len(typed_chunks),
        baseline_chunks=len(baseline_chunks),
        elapsed_seconds=round(time.time() - t0, 2),
    )


def ingest_single_pdf(pdf_path: Path) -> DocumentSummary:
    """Add one PDF to both collections. The other documents stay as they are.

    A new version of a file replaces the chunks of the old one.
    """
    pdf_path = Path(pdf_path)
    manifest = load_manifest()
    stale_doc_ids = _doc_ids_for_pdf_path(manifest, pdf_path)

    summary, page_imgs, doc = ingest_one(pdf_path)

    m_chunks = chunk_document(doc, summary.doc_id, page_imgs)
    save_chunks(summary.doc_id, m_chunks)
    summary.chunk_count = len(m_chunks)

    b_chunks = baseline_chunks_from_pdf(
        pdf_path,
        summary.doc_id,
        max_pages=SETTINGS.max_pages_per_doc,
    )

    _ensure_collection(
        SETTINGS.multimodal_collection, SETTINGS.embed_dim, recreate=False
    )
    _ensure_collection(SETTINGS.baseline_collection, SETTINGS.embed_dim, recreate=False)

    # A changed file has a new doc_id, so remove the rows of its old ids as well.
    for doc_id in {*stale_doc_ids, summary.doc_id}:
        _delete_by_doc_id(SETTINGS.multimodal_collection, doc_id)
        _delete_by_doc_id(SETTINGS.baseline_collection, doc_id)

    _upsert_chunks(SETTINGS.multimodal_collection, m_chunks)
    _upsert_chunks(SETTINGS.baseline_collection, b_chunks)

    # Merge into manifest
    for doc_id in stale_doc_ids:
        if doc_id != summary.doc_id:
            _delete_local_artifacts(doc_id)
        manifest.pop(doc_id, None)
    manifest[summary.doc_id] = {
        **summary.model_dump(),
        "page_images": page_imgs,
        "docling_json": str(DOCLING_DIR / f"{summary.doc_id}.json"),
        "embedding": embedding_name(),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return summary


# --------------------------------------------------------------------------- #
# Read the index
# --------------------------------------------------------------------------- #


def list_documents() -> list[DocumentSummary]:
    manifest = load_manifest()
    return [
        DocumentSummary(
            doc_id=doc_id,
            title=info.get("title", doc_id),
            pdf_path=info.get("pdf_path", ""),
            page_count=info.get("page_count", 0),
            chunk_count=info.get("chunk_count", 0),
        )
        for doc_id, info in manifest.items()
    ]


def search(
    collection: str,
    query_vector,
    limit: int = 12,
    doc_ids: list[str] | None = None,
    element_types: Sequence[str] | None = None,
) -> list[Evidence]:
    client = get_client()
    if not client.collection_exists(collection):
        return []
    must = []
    if doc_ids:
        must.append(rest.FieldCondition(key="doc_id", match=rest.MatchAny(any=doc_ids)))
    if element_types:
        must.append(
            rest.FieldCondition(
                key="element_type", match=rest.MatchAny(any=list(element_types))
            )
        )
    flt = rest.Filter(must=must) if must else None

    res = client.query_points(
        collection_name=collection,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True,
        query_filter=flt,
    )
    return [
        Evidence(chunk=Chunk.model_validate(p.payload), score=float(p.score))
        for p in res.points
    ]


def page_text(doc_id: str, page_num: int) -> Evidence | None:
    """The page chunk of one page. A lookup by document and page, not a vector search."""
    wanted = {
        "doc_id": doc_id,
        "page_num": page_num,
        "element_type": "page_fallback_chunk",
    }
    points, _next = get_client().scroll(
        collection_name=SETTINGS.multimodal_collection,
        scroll_filter=rest.Filter(
            must=[
                rest.FieldCondition(key=key, match=rest.MatchValue(value=value))
                for key, value in wanted.items()
            ]
        ),
        limit=1,
        with_payload=True,
    )
    return Evidence(chunk=Chunk.model_validate(points[0].payload)) if points else None


def embedding_mismatch() -> str | None:
    """A message if the index holds other embeddings than a question gets now.

    Both kinds have 1,536 numbers, so the search would run and return wrong chunks.
    """
    built = {info.get("embedding") for info in load_manifest().values()} - {None}
    if not built or built == {embedding_name()}:
        return None
    return (
        f"The index was built with {' and '.join(sorted(built))} embeddings, but "
        f"questions now use {embedding_name()}. Run `make ingest` again."
    )
