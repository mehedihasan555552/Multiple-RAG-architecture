"""The decision-making layer: one interface, an offline implementation and an LLM-backed one."""

from functools import lru_cache

from django.conf import settings

from .base import Reasoner


@lru_cache(maxsize=4)
def _build(spec: str) -> Reasoner:
    if spec == "local":
        from .local import LocalReasoner

        return LocalReasoner()
    from .llm import LLMReasoner

    return LLMReasoner(spec)


def get_reasoner() -> Reasoner:
    """The reasoner selected by RAG_LLM."""
    return _build(settings.RAG["LLM"])
