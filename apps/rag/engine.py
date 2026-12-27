"""Runs an architecture on a question and records the result."""

import re
from collections.abc import Iterator, Sequence
from time import perf_counter

from langchain_core.documents import Document

from apps.knowledge.base import load_knowledge_base
from apps.reasoning import get_reasoner
from apps.reasoning.base import Reasoner

from .architectures import get_architecture
from .models import QueryRun
from .state import Options, RagContext, Step

_CITATION = re.compile(r"\[(\d+)\]")
_EXCERPT_LENGTH = 300
# A run needs two graph steps per agent search plus a few fixed ones.
_RECURSION_LIMIT = 60


def stream_answer(
    slug: str,
    question: str,
    *,
    collection: str = "demo",
    options: Options | None = None,
    reasoner: Reasoner | None = None,
    record: bool = True,
) -> Iterator[Step | QueryRun]:
    """Yield every step as it completes, then the finished run, which is saved unless ``record`` is off."""
    architecture = get_architecture(slug)
    context = RagContext(load_knowledge_base(collection), reasoner or get_reasoner(), options or Options())
    started = perf_counter()
    state: dict = {}
    stream = architecture.graph.stream(
        {"question": question},
        context=context,
        config={"recursion_limit": _RECURSION_LIMIT},
        stream_mode=["custom", "values"],
        subgraphs=True,
    )
    for namespace, mode, data in stream:
        if mode == "custom":
            yield data
        elif not namespace:  # the state of the outer graph, not of a nested one
            state = data
    draft = state["draft"]
    text, citations = cite(draft.text, state.get("documents", []))
    route = state.get("route")
    run = QueryRun(
        architecture=slug,
        collection=collection,
        question=question,
        answer=text,
        answered=draft.answered,
        route=route.strategy if route else "",
        citations=citations,
        trace=state["trace"],
        reasoner=context.reasoner.name,
        duration_ms=round((perf_counter() - started) * 1000),
    )
    if record:
        run.save()
    yield run


def answer_question(slug: str, question: str, **kwargs) -> QueryRun:
    """Run to completion and return only the result."""
    *_, run = stream_answer(slug, question, **kwargs)
    return run


def cite(text: str, documents: Sequence[Document]) -> tuple[str, list[dict]]:
    """Number the cited documents in order of appearance and describe where each one comes from.

    Numbers that match no document are removed: a language model can make those up.
    """
    order = [int(n) for n in _CITATION.findall(text) if 0 < int(n) <= len(documents)]
    numbering = {old: new for new, old in enumerate(dict.fromkeys(order), start=1)}
    text = _CITATION.sub(lambda m: f"[{numbering[int(m[1])]}]" if int(m[1]) in numbering else "", text)
    text = re.sub(r" +([.,;]|$)", r"\1", re.sub(r" {2,}", " ", text))
    return text, [_describe(documents[old - 1], new) for old, new in numbering.items()]


def _describe(doc: Document, number: int) -> dict:
    meta = doc.metadata
    excerpt = " ".join(doc.page_content.split())
    location = {key: meta[key] for key in ("page", "start", "end", "sql", "path") if key in meta}
    return {
        "number": number,
        "title": meta["title"],
        "section": meta.get("section", ""),
        "source": meta.get("source", ""),
        "modality": meta.get("modality", "text"),
        "retriever": meta.get("retriever", ""),
        "document_id": meta.get("document_id"),
        "excerpt": excerpt[:_EXCERPT_LENGTH] + ("…" if len(excerpt) > _EXCERPT_LENGTH else ""),
        **location,
    }
