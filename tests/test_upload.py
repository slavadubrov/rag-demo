from types import SimpleNamespace
from unittest.mock import Mock

from rag_demo import app


def test_upload_keeps_first_document(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    ingest = Mock(
        return_value=SimpleNamespace(title="paper", page_count=1, chunk_count=1)
    )
    monkeypatch.setattr(app, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(app, "ingest_single_pdf", ingest)
    monkeypatch.setattr(app, "docling_available", lambda: True)
    monkeypatch.setattr(app, "_doc_choices", list)
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"first")
    list(app._ingest_uploaded([str(source)]))
    source.write_bytes(b"other")
    result = list(app._ingest_uploaded([str(source)]))
    assert "different PDF filename" in result[-1][0]
    assert (uploads / source.name).read_bytes() == b"first"
    ingest.assert_called_once()


def test_interrupted_upload_can_retry(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"complete")
    monkeypatch.setattr(app, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(app, "docling_available", lambda: True)
    monkeypatch.setattr(app, "_doc_choices", list)
    ingest = Mock(
        return_value=SimpleNamespace(title="paper", page_count=1, chunk_count=1)
    )
    monkeypatch.setattr(app, "ingest_single_pdf", ingest)

    def interrupt(src, target):
        target.write(src.read(1))
        raise OSError("interrupted")

    with monkeypatch.context() as context:
        context.setattr(app.shutil, "copyfileobj", interrupt)
        list(app._ingest_uploaded([str(source)]))
    assert not (uploads / source.name).exists()
    list(app._ingest_uploaded([str(source)]))
    assert (uploads / source.name).read_bytes() == b"complete"
    ingest.assert_called_once()
