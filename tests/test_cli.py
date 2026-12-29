"""What the command prints and how it exits."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from unittest.mock import patch

import pytest
from openai import OpenAIError
from qdrant_client import QdrantClient

from rag_demo import cli, corpus, embeddings, index
from rag_demo.config import SETTINGS


def run(monkeypatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["rag-demo", *arguments])
    cli.main()


def test_rebuild_without_pdfs_says_what_to_do(folders, monkeypatch):
    with pytest.raises(SystemExit, match="No PDFs in .*make download"):
        run(monkeypatch, "rebuild")


def test_a_wrong_key_stops_the_rebuild_before_the_long_part(folders, monkeypatch):
    with_key = replace(SETTINGS, openai_api_key="wrong", embed_backend="openai")
    monkeypatch.setattr(embeddings, "SETTINGS", with_key)
    with patch("openai.OpenAI") as client:
        client.return_value.embeddings.create.side_effect = OpenAIError("Bad key")
        with pytest.raises(SystemExit, match="did not return embeddings: Bad key"):
            run(monkeypatch, "rebuild")


def test_the_index_is_used_by_one_process_at_a_time(folders, monkeypatch):
    # There is no PDF, so this also shows that the check comes before the long part.
    other = QdrantClient(path=str(index.QDRANT_DIR))
    with pytest.raises(SystemExit, match="Another process uses the index"):
        run(monkeypatch, "rebuild")
    other.close()


@pytest.mark.parametrize("arguments", [("query", "Why?"), ("eval",), ("list",)])
def test_an_empty_index_says_what_to_do(folders, monkeypatch, arguments):
    with pytest.raises(SystemExit, match="The index is empty. Run `make ingest`"):
        run(monkeypatch, *arguments)


def test_query_prints_the_answer_and_the_chunks(small_index, monkeypatch, capsys):
    run(monkeypatch, "query", "How many parameters does net-56 have?", "--top-k", "1")
    printed = capsys.readouterr().out
    assert "OFFLINE MODE" in printed
    assert "Retrieved (table question):" in printed
    assert f"{small_index}::tbl::00001" in printed
    assert "page text" in printed


def test_a_failed_download_exits_with_1(tmp_path, monkeypatch, capsys):
    manifest = tmp_path / "manifest.json"
    entry = {"filename": "doc.pdf", "direct_pdf_url": "https://example.com/doc"}
    manifest.write_text(json.dumps({"documents": [entry]}))

    def refuse(url, dest):
        raise RuntimeError("Unexpected content-type 'text/html'")

    monkeypatch.setattr(corpus, "_stream_download", refuse)
    monkeypatch.setattr(corpus.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit) as stop:
        run(
            monkeypatch,
            *("download", "--manifest", str(manifest), "--target-dir", str(tmp_path)),
        )
    assert stop.value.code == 1
    assert "text/html" in capsys.readouterr().out
