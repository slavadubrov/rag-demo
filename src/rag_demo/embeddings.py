"""Embeddings: OpenAI with a key, a hash of the words without one."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from .config import SETTINGS

EMBED_BATCH = 64
# OpenAI refuses a text with more than 8,192 tokens. A long table can have more.
EMBED_MAX_CHARS = 16_000


class EmbeddingError(RuntimeError):
    """The message is made for the user: for example a wrong key or no network."""


def embedding_name() -> str:
    """The model that ``embed_texts`` uses: the OpenAI model, or "hash" without a key."""
    if SETTINGS.embed_backend == "openai" and SETTINGS.openai_api_key:
        return SETTINGS.embed_model
    return "hash"


def _hash_embed(text: str, dim: int) -> np.ndarray:
    """A fake embedding: every word sets one position of the vector.

    Two texts are similar only if they share words. This is enough to run the
    program and its tests without a key, not to judge the retrieval.
    """
    rng_seed = int(hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()[:16], 16)
    rng = np.random.default_rng(rng_seed)
    base = rng.standard_normal(dim).astype(np.float32) * 0.1

    for tok in set(text.lower().split()):
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16], 16)
        base[h % dim] += 1.0
    n = np.linalg.norm(base)
    if n > 0:
        base /= n
    return base


def _openai_embed(texts: Sequence[str]) -> np.ndarray:
    from openai import OpenAI, OpenAIError

    client = OpenAI(api_key=SETTINGS.openai_api_key, max_retries=5)
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [t[:EMBED_MAX_CHARS] or " " for t in texts[i : i + EMBED_BATCH]]
        try:
            reply = client.embeddings.create(model=SETTINGS.embed_model, input=batch)
        except OpenAIError as e:
            raise EmbeddingError(f"OpenAI did not return embeddings: {e}") from e
        vectors += [d.embedding for d in reply.data]
    return np.array(vectors, dtype=np.float32)


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Return an (N, dim) array of embeddings for the given texts."""
    if not texts:
        return np.zeros((0, SETTINGS.embed_dim), dtype=np.float32)

    if embedding_name() != "hash":
        return _openai_embed(texts)
    return np.stack([_hash_embed(t, SETTINGS.embed_dim) for t in texts]).astype(
        np.float32
    )


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]
