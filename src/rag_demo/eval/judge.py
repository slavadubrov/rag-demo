"""Optional judge: a model compares the two answers to one question."""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, Field

from ..answer import MAX_OUTPUT_TOKENS, TIMEOUT_SECONDS
from ..config import SETTINGS
from ..schema import AnswerPayload

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are a strict evaluator comparing two RAG answers.
Score each answer 1-5 on:
- groundedness (does it stay tied to the cited evidence?),
- completeness (does it actually answer the question?),
- visual reasoning (does it correctly use figure/table evidence when relevant?).

Then return JSON only, with this exact schema:
{
  "multimodal_score": <int 1-5>,
  "baseline_score": <int 1-5>,
  "winner": "multimodal" | "baseline" | "tie",
  "rationale": "<= 60 words>"
}
"""


class Verdict(BaseModel):
    multimodal_score: int = Field(ge=1, le=5)
    baseline_score: int = Field(ge=1, le=5)
    winner: Literal["multimodal", "baseline", "tie"]
    rationale: str = ""


def judge_pair(
    question: str, multimodal: AnswerPayload, baseline: AnswerPayload
) -> Verdict | None:
    """Return the verdict, or None without a key or without a valid reply."""
    if not SETTINGS.openai_api_key:
        return None
    from openai import OpenAI

    prompt = (
        f"Question:\n{question}\n\n"
        f"Multimodal answer:\n{multimodal.answer}\n\n"
        f"Baseline answer:\n{baseline.answer}\n"
    )
    try:
        reply = OpenAI(api_key=SETTINGS.openai_api_key).chat.completions.create(
            model=SETTINGS.answer_model,
            messages=[
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            timeout=TIMEOUT_SECONDS,
            response_format={"type": "json_object"},
        )
        return Verdict.model_validate_json(reply.choices[0].message.content or "")
    except Exception as e:
        logger.warning("No verdict for %r: %s", question, e)
        return None
