# PDF RAG with and without vision

Ask questions about PDFs with charts and tables. You get two answers side by side: one from the plain page text, and one from a model that also sees the figures.

Many RAG systems extract the text of a PDF and leave the pictures behind. That works for a contract. For a paper or a report with charts you should check what gets lost, before you pay for vision in your own system. This project runs both ways on the same files. You can also copy its ingestion code: it turns a [Docling](https://github.com/docling-project/docling) document into chunks with a type, a page number and the picture of each figure and table.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/chart-in-two-indexes.dark.svg">
  <img alt="Figure 1 of the ResNet paper in both indexes. The baseline index has the axis numbers, the curve names and the caption, but no curves. The multimodal index has the caption and the picture. The words say that the deeper network is worse; only the picture says how much: about 6% training error with 56 layers and 1.5% with 20." src="docs/diagrams/chart-in-two-indexes.svg" width="840">
</picture>

## Run it

You need [uv](https://docs.astral.sh/uv/), Make and 3 GB of free disk space. The packages take 1.5 GB on macOS and more on Linux, where PyTorch brings its CUDA libraries. The first `make ingest` also downloads about 530 MB of Docling models. You do not need a graphics card.

For real answers you need an OpenAI API key. One answer with the default model `gpt-6-luna` costs less than $0.01, and the embeddings of the ten example PDFs cost a few cents. Both numbers are calculated from the limits in the code and the prices of December 2026.

```bash
make setup
make env          # creates .env: put your OPENAI_API_KEY in it before you go on
make download     # ten public papers and reports; or copy your own PDFs to corpus/
make ingest       # reads the PDFs and builds both indexes; this takes minutes
make app          # http://127.0.0.1:7860
```

Pick a sample question and press **Ask**. The page shows both answers, the pictures that the model got, all retrieved chunks, and how many citations name a page that was really retrieved.

You can also ask in the terminal. Without a key, the command prints the best chunk instead of an answer. This is what the text index finds for the question in the figure:

```text
$ uv run rag-demo query "What does Figure 1 in the ResNet paper actually show?" --mode baseline
[OFFLINE MODE: no OPENAI_API_KEY]

Best chunk (page 1, page_fallback_chunk):

> ImageNet dataset [36] all exploit … 0 1 2 3 4 5 6 0 10 20 iter. (1e4) training error (%) …

[resnet_2015_1e0651b6, p.1]

Retrieved (figure question):
      0.124  p.1    resnet_2015_1e0651b6::base::00003
      0.107  p.7    resnet_2015_1e0651b6::base::00037
```

Leave out `--mode baseline` to use the multimodal index.

## How it works

Docling splits each page into its parts, and every part becomes a chunk with a type. At question time two word lists, not a model, decide which types are searched.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/question-to-request.dark.svg">
  <img alt="Page 5 of the ResNet paper becomes five kinds of chunks: table, figure, caption, section and page. The question asks for parameters, a table word, so figure chunks are not searched. The request to gpt-6-luna has the 6 best chunks, the text of the pages of the best 3, and up to 3 pictures. Then the code checks that each citation names a retrieved page." src="docs/diagrams/question-to-request.svg" width="840">
</picture>

The baseline cuts the plain page text into pieces of about 1,000 characters, searches all of them and sends no picture. Both ways use the same pages, embeddings and answer model.

[How it works](docs/how-it-works.md) has the details: the chunk types, the files in `data/`, the request to the model, and where to change each part.

## Use it on your own PDFs

1. Copy your PDFs to `corpus/` and run `make ingest`. For a single file, use "Add documents" on the page.
2. Ask questions whose answers you know. Look at the ones where the two answers differ, and open the page of the PDF.
3. For a repeatable test, add your files to `files/corpus_manifest.json` with a `filename` and a list of `benchmark_questions`, then run `uv run rag-demo eval --only your.pdf`.

The report `data/eval/eval.md` tells for each question whether a table or figure chunk was found, whether the citations name retrieved pages, and whether the model refused to answer. [Evaluation](docs/evaluation.md) explains the columns and the optional judge.

## Settings

Set these in `.env`. After a change of the first three or the last two, run `make ingest` again.

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | none | without it: a search by shared words, and no written answers |
| `EMBED_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `EMBED_DIM` | `1536` | length of its vectors |
| `ANSWER_MODEL` | `gpt-6-luna` | OpenAI chat model; it must accept images |
| `PAGE_RENDER_DPI` | `150` | resolution of the page pictures and crops |
| `MAX_PAGES_PER_DOC` | `60` | pages read from each PDF |

## Limits

- The repository has no benchmark result. It does not claim that vision is better; it shows you both answers for your files.
- A figure is found by its caption, not by its look. Without a caption, only the page around it can lead there.
- The word lists for table and figure questions are English.
- The citation check compares page numbers. It cannot tell whether a claim is true.
- One process at a time can use the local index. Stop the page before you use the terminal commands.

## Development

```bash
make format       # sort imports, fix, format
make check        # lint, types, security scan, tests
```

The tests need no key, no Docling models and no network. The project supports Python 3.12 to 3.14; uv installs 3.14. `make help` lists all targets.

License: [MIT](LICENSE).
