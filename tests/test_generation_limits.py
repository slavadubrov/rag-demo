from dataclasses import replace
from unittest.mock import patch

from rag_demo import answer
from rag_demo.eval import judge


def test_generation_has_limits_and_hides_provider_errors(monkeypatch):
    settings = replace(answer.SETTINGS, openai_api_key="test")
    monkeypatch.setattr(answer, "SETTINGS", settings)
    monkeypatch.setattr(judge, "SETTINGS", settings)
    with patch("openai.OpenAI") as factory:
        create = factory.return_value.chat.completions.create
        create.side_effect = RuntimeError("private marker")
        reply = answer.generate_answer("query", "baseline", [])
        assert "private marker" not in reply.answer
        chunks = list(answer.stream_answer("query", "baseline", []))
        assert "private marker" not in str(chunks)
        assert judge.judge_pair("query", reply, reply) is None
        assert create.call_count == 3
        for call in create.call_args_list:
            assert call.kwargs["timeout"] == 60
            assert call.kwargs["max_completion_tokens"] == 2048
