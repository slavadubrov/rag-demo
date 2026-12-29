"""The command ``rag-demo``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import EVAL_DIR
from .corpus import (
    DEFAULT_MANIFEST,
    DEFAULT_TARGET_DIR,
    download_corpus,
)
from .corpus import render_report as render_download_report
from .embeddings import EmbeddingError
from .index import embedding_mismatch, list_documents, rebuild_index
from .pipeline import query

EMPTY_INDEX = "The index is empty. Run `make ingest` first."


def cmd_download(args: argparse.Namespace) -> None:
    results = download_corpus(
        manifest_path=args.manifest,
        target_dir=args.target_dir,
        overwrite=args.overwrite,
        only=args.only,
    )
    print(render_download_report(results))
    if any(r.status == "failed" for r in results):
        sys.exit(1)


def cmd_rebuild(args: argparse.Namespace) -> None:
    try:
        report = rebuild_index()
    except FileNotFoundError as e:
        sys.exit(str(e))
    for d in report.documents:
        print(f"{d.doc_id}\t{d.page_count} pages\t{d.chunk_count} chunks")
    print(
        f"Indexed {report.multimodal_chunks} multimodal chunks and "
        f"{report.baseline_chunks} baseline chunks in {report.elapsed_seconds} s."
    )


def cmd_list(args: argparse.Namespace) -> None:
    documents = list_documents()
    if not documents:
        sys.exit(EMPTY_INDEX)
    for d in documents:
        print(f"{d.doc_id}\t{d.page_count} pages\t{d.chunk_count} chunks\t{d.title}")


def _require_index() -> None:
    if not list_documents():
        sys.exit(EMPTY_INDEX)
    if message := embedding_mismatch():
        sys.exit(message)


def cmd_query(args: argparse.Namespace) -> None:
    _require_index()
    payload = query(
        args.question,
        mode=args.mode,
        doc_ids=args.docs.split(",") if args.docs else None,
        top_k=args.top_k,
    )
    print(payload.answer)
    print(f"\nRetrieved ({payload.debug['kind']} question):")
    for e in payload.evidence:
        score = "page text" if e.score is None else f"{e.score:.3f}"
        print(f"  {score:>9}  p.{e.chunk.page_num:<4} {e.chunk.chunk_id}")
    if check := payload.debug.get("citation_check"):
        print(
            f"\nCitations that name a retrieved page: {check['valid_count']} of "
            f"{len(check['cited'])}. Pictures sent: {payload.debug['images_attached']}."
        )


def cmd_app(args: argparse.Namespace) -> None:
    from .app import main as launch

    launch()


def cmd_eval(args: argparse.Namespace) -> None:
    from .eval import render_markdown, run_eval, write_reports

    _require_index()
    report = run_eval(
        corpus_manifest_path=args.manifest,
        only_filenames=args.only,
        max_questions_per_doc=args.max_questions,
        top_k=args.top_k,
        use_judge=args.judge,
    )
    write_reports(report, args.json, args.report)
    print(render_markdown(report))
    print(f"\nWrote {args.report}\nWrote {args.json}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag-demo")
    sub = p.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="Download the ten example PDFs to corpus/.")
    dl.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    dl.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    dl.add_argument(
        "--only", nargs="*", metavar="FILE", help="only these files of the manifest"
    )
    dl.add_argument("--overwrite", action="store_true", help="download again")
    dl.set_defaults(func=cmd_download)

    rb = sub.add_parser(
        "rebuild", help="Read every PDF in corpus/ and build both indexes from zero."
    )
    rb.set_defaults(func=cmd_rebuild)

    ls = sub.add_parser("list", help="List the documents in the index.")
    ls.set_defaults(func=cmd_list)

    q = sub.add_parser("query", help="Ask one question.")
    q.add_argument("question")
    q.add_argument("--mode", choices=["multimodal", "baseline"], default="multimodal")
    q.add_argument("--docs", default="", help="doc_ids with commas; default: all")
    q.add_argument("--top-k", type=int, default=6, help="chunks to search for")
    q.set_defaults(func=cmd_query)

    app = sub.add_parser("app", help="Start the web page.")
    app.set_defaults(func=cmd_app)

    ev = sub.add_parser(
        "eval", help="Run the benchmark questions of the manifest in both modes."
    )
    ev.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ev.add_argument("--only", nargs="*", metavar="FILE", help="only these documents")
    ev.add_argument("--max-questions", type=int, help="questions per document")
    ev.add_argument("--top-k", type=int, default=6)
    ev.add_argument(
        "--judge", action="store_true", help="one more model call per question"
    )
    ev.add_argument("--report", type=Path, default=EVAL_DIR / "eval.md")
    ev.add_argument("--json", type=Path, default=EVAL_DIR / "eval.json")
    ev.set_defaults(func=cmd_eval)

    return p


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args()
    try:
        args.func(args)
    except EmbeddingError as e:
        sys.exit(str(e))
    except RuntimeError as e:
        if "already accessed by another instance" not in str(e):
            raise
        sys.exit(
            "Another process uses the index, probably the web page. Stop it first."
        )


if __name__ == "__main__":
    main()
