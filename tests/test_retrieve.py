"""The kind of a question, and which chunks it gets."""

from __future__ import annotations

import pytest

from rag_demo.retrieve import infer_query_kind, retrieve

from .conftest import FIGURE_CAPTION


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("How many parameters does ResNet-50 have?", "table"),
        ("What tables report the progress by region?", "table"),
        ("Compare BLEU scores across models.", "table"),
        ("What does Figure 3 show about attention?", "figure"),
        ("What is in Fig. 3?", "figure"),
        ("Which charts have two curves?", "figure"),
        ("Show me the chart and the table.", "mixed"),
        ("Summarize this paper.", "text"),
    ],
)
def test_words_decide_the_kind(question, kind):
    assert infer_query_kind(question) == kind


@pytest.mark.parametrize(
    ("question", "never", "found"),
    [
        ("How many parameters has the network?", "figure_chunk", "table_chunk"),
        ("What does the figure show?", "table_chunk", "figure_chunk"),
    ],
)
def test_the_kind_leaves_out_one_chunk_type(small_index, question, never, found):
    evidence, debug = retrieve(question, "multimodal", [small_index], top_k=12)
    types = {e.chunk.element_type for e in evidence}
    assert never not in types and never not in debug["searched"]
    assert found in types


def test_a_figure_does_not_take_two_places(small_index):
    evidence, _debug = retrieve("figure 1 training error", "multimodal", None)
    assert [e.chunk.text for e in evidence].count(FIGURE_CAPTION) == 1


def test_a_table_question_still_finds_the_caption_of_a_figure(small_index):
    evidence, _debug = retrieve("training error value", "multimodal", None)
    captions = [e.chunk for e in evidence if e.chunk.text == FIGURE_CAPTION]
    assert [c.element_type for c in captions] == ["caption_chunk"]
    assert captions[0].crop_ref


def test_page_texts_follow_without_a_score(small_index):
    evidence, _debug = retrieve(FIGURE_CAPTION, "multimodal", None, top_k=1)
    best, page = evidence
    assert best.score is not None
    assert (page.chunk.element_type, page.chunk.page_num, page.score) == (
        "page_fallback_chunk",
        1,
        None,
    )


def test_no_chunk_comes_twice(small_index):
    evidence, _debug = retrieve("figure of the training", "multimodal", None, top_k=12)
    ids = [e.chunk.chunk_id for e in evidence]
    assert len(ids) == len(set(ids))


def test_baseline_gets_plain_page_text_only(small_index):
    evidence, debug = retrieve("network parameters", "baseline", [small_index])
    assert [e.chunk.page_num for e in evidence] == [2, 1]
    assert all("::base::" in e.chunk.chunk_id for e in evidence)
    assert debug["evidence"][0]["score"] == round(evidence[0].score, 3)
