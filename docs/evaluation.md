# Evaluation

`files/corpus_manifest.json` has 30 questions, three for each of the ten example PDFs. The evaluation asks each question in both modes, only in its own document, and writes `data/eval/eval.md` and `data/eval/eval.json`.

```bash
make eval                                               # one question per document: 20 answers
uv run rag-demo eval --only resnet_2015.pdf             # one document
uv run rag-demo eval                                    # all questions: 60 answers
make eval-judge                                         # all questions, and a model compares the answers: 90 calls
```

## What it measures

| Column in `eval.md` | Meaning |
| --- | --- |
| expected, routed | the kind of the question by its label, and the kind that `retrieve.py` gave it |
| type found | a chunk of the expected type is among the retrieved ones (multimodal only: baseline chunks have no type) |
| citations ok | every page that the answer cites was retrieved; a dash means that the answer cites nothing |
| refused | the model says that the evidence is insufficient |
| judge | which answer the judge prefers |

The block at the top has the shares over all questions, the mean length of the answers and the mean time. The last table counts the chunks of each type for each document. A document without table and figure chunks has a note: Docling found nothing there that a picture could help with.

## The judge

With `--judge` the answer model reads the question and both answers. It gives each a score from 1 to 5 and names a winner.

- It sees neither the PDF nor the retrieved chunks. It cannot tell whether a number is right.
- It sees the multimodal answer first, always.
- It is the same model that wrote the answers.

Use it to find questions worth reading. Do not report its scores as accuracy.

## Limits

- The questions were written with the documents open. They do not say how the search does on questions of real users.
- The label "expected" comes from a word list too (`expected_kind()` in `eval/retrieval_eval.py`), so it can be wrong.
- "Citations ok" checks page numbers, not claims.
