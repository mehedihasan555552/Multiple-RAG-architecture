"""Small ONNX models that run on the CPU: embeddings, a cross-encoder and speech recognition.

They are loaded on first use and shared by the whole process. ONNX Runtime and CTranslate2
sessions are safe to call from several threads at once.
"""

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from threading import Lock

import numpy as np
from django.conf import settings
from langchain_core.embeddings import Embeddings


class LocalEmbeddings(Embeddings):
    """LangChain embeddings backed by fastembed. BGE models encode queries and passages differently."""

    def __init__(self, model_name: str, cache_dir: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class _Cache[K, V]:
    """A small thread-safe cache that forgets the oldest entries. One run scores the same text repeatedly."""

    def __init__(self, size: int):
        self._entries: OrderedDict[K, V] = OrderedDict()
        self._size = size
        self._lock = Lock()

    def fill(self, keys: Sequence[K], compute: Callable[[list[K]], Iterable[V]]) -> list[V]:
        """The values for all keys, computing only those that are missing."""
        with self._lock:
            found = {key: self._entries[key] for key in keys if key in self._entries}
        missing = [key for key in dict.fromkeys(keys) if key not in found]
        if missing:
            new = dict(zip(missing, compute(missing), strict=True))
            found |= new
            with self._lock:
                self._entries |= new
                while len(self._entries) > self._size:
                    self._entries.popitem(last=False)
        return [found[key] for key in keys]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class RelevanceModel:
    """How well a passage answers a question, on the scale of cross-encoder logits.

    A cross-encoder reads both texts together and is very good at telling an answer from a passage that
    is merely similar. It is trained on web searches, though, and often misses an answer in different
    words: "someone stole my laptop" and "a lost device". Embeddings do see that. Where the
    cross-encoder is not convinced, a high enough similarity therefore speaks for the passage.
    """

    CONVINCED = 1.0
    # Similarity on the logit scale: 0.64 is as good as irrelevant (-7.5), 0.78 as good as relevant (1).
    _SCALE, _CENTRE = 60.0, 0.765

    def __init__(self, model_name: str, cache_dir: str, embeddings: LocalEmbeddings):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._cross_encoder = TextCrossEncoder(model_name, cache_dir=cache_dir)
        self._embeddings = embeddings
        self._logits: _Cache[tuple[str, str], float] = _Cache(50_000)
        self._vectors: _Cache[str, np.ndarray] = _Cache(20_000)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        logits = self._logits.fill(
            [(query, p) for p in passages],
            lambda pairs: map(float, self._cross_encoder.rerank(query, [p for _, p in pairs])),
        )
        doubtful = [p for p, logit in zip(passages, logits, strict=True) if logit < self.CONVINCED]
        if not doubtful:
            return logits
        support = dict(zip(doubtful, self._similarity(query, doubtful), strict=True))
        return [max(logit, support.get(p, logit)) for p, logit in zip(passages, logits, strict=True)]

    def forget(self) -> None:
        """Drop all remembered scores, so that a measurement starts from the same point every time."""
        self._logits.clear()
        self._vectors.clear()

    def _similarity(self, query: str, passages: Sequence[str]) -> list[float]:
        embed = lambda texts: map(np.array, self._embeddings.embed_documents(texts))  # noqa: E731
        vectors = np.stack(self._vectors.fill(passages, embed))
        cosine = vectors @ np.array(self._embeddings.embed_query(query))
        return ((cosine - self._CENTRE) * self._SCALE).tolist()


_load_lock = Lock()


@lru_cache(maxsize=1)
def _embeddings() -> LocalEmbeddings:
    return LocalEmbeddings(settings.RAG["EMBEDDING_MODEL"], str(settings.RAG["MODEL_CACHE"]))


@lru_cache(maxsize=1)
def _relevance_model() -> RelevanceModel:
    return RelevanceModel(settings.RAG["RERANKER_MODEL"], str(settings.RAG["MODEL_CACHE"]), _embeddings())


@lru_cache(maxsize=1)
def _speech_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        settings.RAG["WHISPER_MODEL"],
        device="cpu",
        compute_type="int8",
        download_root=str(settings.RAG["MODEL_CACHE"]),
    )


# lru_cache alone would let two threads load the same model at the same time.
def embeddings() -> LocalEmbeddings:
    with _load_lock:
        return _embeddings()


def relevance_model() -> RelevanceModel:
    with _load_lock:
        return _relevance_model()


def speech_model():
    with _load_lock:
        return _speech_model()
