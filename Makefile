.DEFAULT_GOAL := help
.PHONY: help setup env download ingest app list query eval eval-judge \
	format lint types scan test check clean clean-data clean-corpus

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

env: ## Create .env from .env.example, unless it exists
	@if [ -f .env ]; then echo ".env exists already"; else cp .env.example .env; echo "Created .env. Put your OPENAI_API_KEY in it."; fi

# ---- Build the index ----------------------------------------------------------

download: ## Download the ten example PDFs to corpus/
	uv run rag-demo download

ingest: ## Read every PDF in corpus/ and build both indexes
	uv run rag-demo rebuild

list: ## List the documents in the index
	uv run rag-demo list

# ---- Ask ----------------------------------------------------------------------

app: ## Start the web page on http://127.0.0.1:7860
	uv run rag-demo app

query: ## Ask one question: make query Q="What does Figure 1 show?"
	@if [ -z "$(Q)" ]; then echo 'usage: make query Q="your question"'; exit 2; fi
	uv run rag-demo query "$(Q)"

eval: ## Ask one benchmark question per document in both modes
	uv run rag-demo eval --max-questions 1

eval-judge: ## Ask all benchmark questions, and let a model compare the answers
	uv run rag-demo eval --judge

# ---- Checks -------------------------------------------------------------------

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked pyrefly check

scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests: no key, no Docling models, no network
	uv run --locked pytest -q

check: lint types scan test ## Everything above; run it before a commit

# ---- Delete -------------------------------------------------------------------

clean: clean-data clean-corpus ## Delete the index and all PDFs in corpus/

clean-data: ## Delete the index, the page pictures and the evaluation reports
	rm -rf data

clean-corpus: ## Delete all PDFs in corpus/, also your own
	find corpus -name '*.pdf' -delete
