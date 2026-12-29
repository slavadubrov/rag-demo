# How it works

rag-demo builds two indexes from the same PDFs and answers a question from either of them.

| | multimodal | baseline |
| --- | --- | --- |
| Reads the PDF with | Docling: layout, tables, figures | PyMuPDF: plain text |
| A chunk is | a section, a table, a figure, a caption or a page | about 1,000 characters of one page |
| A search covers | the chunk types that fit the question | everything |
| The model gets | text and up to three pictures | text |
| Qdrant collection | `multimodal_chunks` | `baseline_chunks` |

Both read the same pages, use the same embeddings and the same answer model.

## From PDF to chunks

`make ingest` runs `rebuild_index()` in `src/rag_demo/index.py`. For each PDF:

1. **Name.** The document id is the file name plus 8 characters of a hash of the content, for example `resnet_2015_1e0651b6`. A changed file gets a new id.
2. **Page pictures.** PyMuPDF saves each page as a PNG at 150 DPI, at most 60 pages.
3. **Layout.** Docling finds headings, text blocks, tables, figures and captions. It cuts out figures and tables, also at 150 DPI. Its own default of 72 DPI makes the numbers on a small chart unreadable.
4. **Chunks.** `chunk_document()` walks through the document in reading order.
5. **Embeddings.** Each chunk text becomes one vector. A text is cut at 16,000 characters for the embedding only.

| Chunk type | Text | Picture |
| --- | --- | --- |
| `section_chunk` | text under one heading; ends after 900 characters or at the page end | page |
| `table_chunk` | caption and cells as Markdown | the table |
| `figure_chunk` | the caption | the figure |
| `caption_chunk` | the caption of a figure once more, or a caption that belongs to nothing | the figure |
| `page_fallback_chunk` | the text of a whole page, at most 4,000 characters | page |

Each chunk also has its page number, its place on the page and the headings above it. Page headers and footers are left out.

The second copy of a figure's caption exists for table questions: they never search figure chunks, but the caption still leads them to the figure.

## Files in `data/`

You can delete the folder at any time and build it again.

| Path | Content |
| --- | --- |
| `pages/<doc_id>/page_0001.png` | page pictures |
| `crops/<doc_id>/figure_00001.png`, `table_00001.png` | cut out figures and tables |
| `docling/<doc_id>.json` | the parsed document |
| `chunks/<doc_id>.jsonl` | the chunks, one JSON object per line |
| `qdrant/` | both collections |
| `manifest.json` | the documents in the index and the embedding model |

## From question to chunks

`retrieve()` in `src/rag_demo/retrieve.py`:

1. Two word lists give the question a kind. No model is called.

   | Kind | Example word | Not searched |
   | --- | --- | --- |
   | `table` | parameters, score, accuracy, "how many" | `figure_chunk` |
   | `figure` | figure, chart, diagram, architecture, show | `table_chunk` |
   | `mixed` | words from both lists | |
   | `text` | no word from either list | |

2. One vector search returns the 6 best chunks. A caption is dropped if its figure was found too.
3. The page texts of the best three chunks are added, without a score.

The baseline makes one search over all its chunks and adds nothing. A wrong kind has a small effect: it hides one chunk type, and section, caption and page chunks are always searched.

## The request to the model

`stream_answer()` in `src/rag_demo/answer.py` makes one Chat Completions call:

- **System prompt.** Use only the supplied evidence, end each claim with `[doc_id, p.X]`, and say so when the evidence is not sufficient.
- **Text.** The question, then every chunk with a line such as `[1] doc=resnet_2015_1e0651b6 page=5 type=table_chunk section=…`.
- **Pictures** (multimodal only). At most three, one per page. Figures, tables and captions come first and send the cut out picture. Other chunks send the picture of their page.

The answer arrives as a stream. The call has a limit of 8,192 output tokens, which include the reasoning, and a timeout of 60 seconds. If it fails, the page shows the error of the provider.

## The citation check

`check_citations()` reads every `[doc_id, p.X]` in the answer and looks for that page among the retrieved chunks. A shortened id such as `resnet` counts, because models often shorten it.

The check finds invented pages. It does not tell whether the claim is true.

## Without a key

Without `OPENAI_API_KEY` the program uses hash embeddings: two texts are similar only if they share words. Instead of an answer you see the best chunk. This is enough to try the page and to run the tests, not to judge the retrieval.

Hash and OpenAI embeddings do not mix. The index remembers which one it has, and a question with the other one stops with a message. Run `make ingest` again after you add a key.

## Add or replace one document

"Add to the index" on the page copies the PDF to `corpus/uploads/` and indexes only this file. A file with the same name replaces the old version in both collections. `make ingest` reads the uploads again, together with everything else in `corpus/`.

The local Qdrant store allows one process at a time. Stop the page before you run `make ingest`, `make query` or `make eval`.

## Where to change it

| To change | Look at |
| --- | --- |
| how a PDF is cut | `_Chunker` and the three sizes at the top of `ingest.py` |
| which words make a table or figure question | `_TABLE_WORDS`, `_FIGURE_WORDS` in `retrieve.py` |
| the rules for the answer | `SYSTEM_PROMPT` in `answer.py` |
| how many pictures the model gets | `MAX_IMAGES` in `answer.py` |
| the vector store | `index.py`; no other module imports Qdrant |
| the example PDFs and their questions | `files/corpus_manifest.json` |
