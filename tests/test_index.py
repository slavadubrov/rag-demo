"""Build the index, change a file, add a file, and change the embeddings."""

from __future__ import annotations

import json
from dataclasses import replace

from rag_demo import embeddings, index
from rag_demo.config import SETTINGS
from rag_demo.embeddings import embed_query
from rag_demo.ingest import load_chunks
from rag_demo.pipeline import query

from .conftest import write_pdf


def documents_found(collection: str) -> set[str]:
    evidence = index.search(collection, embed_query("parameters"), limit=100)
    return {e.chunk.doc_id for e in evidence}


def test_rebuild_fills_both_collections(small_index):
    for collection in (SETTINGS.multimodal_collection, SETTINGS.baseline_collection):
        assert documents_found(collection) == {small_index}
    (document,) = index.list_documents()
    assert document.page_count == 2
    assert document.chunk_count == len(load_chunks(small_index))


def test_a_new_version_of_a_file_replaces_the_old_one(small_index, folders):
    path = write_pdf(folders / "corpus/uploads/paper.pdf", "First edition")
    old = index.ingest_single_pdf(path).doc_id
    new = index.ingest_single_pdf(write_pdf(path, "Second edition")).doc_id
    assert new != old
    for collection in (SETTINGS.multimodal_collection, SETTINGS.baseline_collection):
        assert documents_found(collection) == {small_index, new}
    assert set(json.loads(index.MANIFEST_PATH.read_text())) == {small_index, new}
    assert not (folders / "data/pages" / old).exists()
    assert (folders / "data/pages" / new).exists()


def test_offline_question_from_start_to_end(small_index):
    for mode in ("multimodal", "baseline"):
        payload = query("How many parameters does net-56 have?", mode, [small_index])
        assert "OFFLINE MODE" in payload.answer
        assert payload.evidence[0].chunk.page_num == 2
        assert payload.debug["kind"] == "table"


def test_other_embeddings_than_the_index_has_are_reported(small_index, monkeypatch):
    assert index.embedding_mismatch() is None
    with_key = replace(SETTINGS, openai_api_key="test", embed_backend="openai")
    monkeypatch.setattr(embeddings, "SETTINGS", with_key)
    message = index.embedding_mismatch()
    assert "built with hash" in message and "make ingest" in message
