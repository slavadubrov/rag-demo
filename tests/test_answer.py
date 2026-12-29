"""The model call, the pictures and the citation check. OpenAI is replaced."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from rag_demo import answer
from rag_demo.answer import check_citations, select_images
from rag_demo.eval import judge
from rag_demo.schema import Chunk, Evidence


def evidence(page: int, element_type: str = "section_chunk", **fields) -> Evidence:
    chunk = Chunk(
        chunk_id=f"resnet_1e0651b6::{element_type}::{page}",
        doc_id="resnet_1e0651b6",
        page_num=page,
        element_type=element_type,
        text=f"Text of page {page}",
        **fields,
    )
    return Evidence(chunk=chunk, score=0.5)


@pytest.fixture
def create(monkeypatch):
    """The method that sends a chat request, replaced."""
    settings = replace(answer.SETTINGS, openai_api_key="test")
    monkeypatch.setattr(answer, "SETTINGS", settings)
    monkeypatch.setattr(judge, "SETTINGS", settings)
    with patch("openai.OpenAI") as client:
        yield client.return_value.chat.completions.create


def stream_of(*texts: str) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=t))])
        for t in texts
    ]


def test_citations_are_compared_with_the_retrieved_pages():
    text = (
        "One [resnet_1e0651b6, p.5]. Two [ResNet, p. 6]. "
        "Three [resnet_1e0651b6, p.99]. Four [clip, p.5]. The top 5 error."
    )
    check = check_citations(text, [evidence(5), evidence(6)])
    assert check["valid_count"] == 2
    assert [(c["doc_id"], c["page_num"]) for c in check["cited"][2:]] == [
        ("resnet_1e0651b6", 99),
        ("clip", 5),
    ]


def test_one_picture_for_each_page_and_crops_first(tmp_path):
    def png(name: str) -> str:
        Image.new("RGB", (4, 4)).save(tmp_path / f"{name}.png")
        return str(tmp_path / f"{name}.png")

    page = {n: png(f"page{n}") for n in range(1, 6)}
    crop = png("crop")
    picked = select_images(
        [
            evidence(1, image_ref=page[1]),
            evidence(2, image_ref=page[2]),
            evidence(2, "figure_chunk", image_ref=page[2], crop_ref=crop),
            evidence(3, image_ref=str(tmp_path / "missing.png")),
            evidence(4, image_ref=page[4]),
            evidence(5, image_ref=page[5]),
        ]
    )
    assert [path for _e, path in picked] == [crop, page[1], page[4]]


def test_the_model_gets_the_text_and_the_picture(create, tmp_path):
    crop = tmp_path / "crop.png"
    Image.new("RGB", (4, 4)).save(crop)
    create.return_value = stream_of("Two curves ", "[resnet, p.1].")
    chunk = evidence(1, "figure_chunk", crop_ref=str(crop))

    steps = list(
        answer.stream_answer("What does Figure 1 show?", "multimodal", [chunk])
    )

    assert [text for text, _payload in steps[:2]] == [
        "Two curves ",
        "Two curves [resnet, p.1].",
    ]
    payload = steps[-1][1]
    assert payload.answer == "Two curves [resnet, p.1]."
    assert payload.debug["images_attached"] == 1
    assert payload.debug["citation_check"]["invalid_count"] == 0

    request = create.call_args.kwargs
    text, _label, picture = request["messages"][1]["content"]
    assert "Text of page 1" in text["text"]
    assert picture["image_url"]["url"].startswith("data:image/png;base64,")
    assert "temperature" not in request  # a reasoning model may refuse it


def test_the_baseline_sends_no_picture(create, tmp_path):
    page = tmp_path / "page.png"
    Image.new("RGB", (4, 4)).save(page)
    create.return_value = stream_of("ok")
    payload = answer.generate_answer(
        "?", "baseline", [evidence(1, image_ref=str(page))]
    )
    assert payload.debug["images_attached"] == 0
    assert len(create.call_args.kwargs["messages"][1]["content"]) == 1


def test_a_failed_call_shows_the_reason(create):
    create.side_effect = RuntimeError("The model `gpt-0` does not exist")
    payload = answer.generate_answer("?", "baseline", [])
    assert "The model `gpt-0` does not exist" in payload.answer
    assert judge.judge_pair("?", payload, payload) is None
    for call in create.call_args_list:
        assert call.kwargs["timeout"] == answer.TIMEOUT_SECONDS
        assert call.kwargs["max_completion_tokens"] == answer.MAX_OUTPUT_TOKENS


def test_without_a_key_the_best_chunk_is_shown():
    payload = answer.generate_answer("?", "multimodal", [evidence(3), evidence(4)])
    assert "OFFLINE MODE" in payload.answer
    assert "Text of page 3" in payload.answer
    assert "Nothing was retrieved" in answer.generate_answer("?", "baseline", []).answer
