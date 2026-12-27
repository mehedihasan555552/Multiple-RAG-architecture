"""The state that flows through every graph, and the read-only context the nodes work with."""

import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from time import perf_counter
from typing import Annotated, Any, TypedDict, get_type_hints

from langchain_core.documents import Document
from langgraph.runtime import Runtime

from apps.knowledge.base import KnowledgeBase
from apps.reasoning.base import Draft, Reasoner, Source


@dataclass(frozen=True)
class Options:
    """Settings a caller may change per question."""

    top_k: int = 4  # passages given to the reasoner
    candidates: int = 20  # passages considered before reranking
    hops: int = 3  # longest chain followed in the knowledge graph
    max_steps: int = 8  # searches an agent may run
    max_attempts: int = 2  # searches and drafts Self-RAG may use before it declines
    modules: tuple[Source, ...] = ("vector", "keyword", "sql", "graph")
    filters: Mapping[str, str | int] = field(default_factory=dict)


@dataclass(frozen=True)
class RagContext:
    kb: KnowledgeBase
    reasoner: Reasoner
    options: Options


class Step(TypedDict):
    """One entry of the trace that explains how an answer came about."""

    step: str
    summary: str
    duration_ms: float


class RagState(TypedDict, total=False):
    question: str
    # Evidence for the answer. The numbers cited in the answer refer to positions in this list.
    documents: list[Document]
    draft: Draft
    trace: Annotated[list[Step], operator.add]


Node = Callable[[Any, RagContext], dict[str, Any]]


def node(function: Node):
    """Turn ``f(state, context)`` into a LangGraph node that records what it did and how long it took.

    The function returns a state update with an extra "summary" entry for the trace. The step is also
    sent to the stream, which is how clients follow a run while it is still going. A node that ran
    another graph returns that graph's trace, and its own step goes after it.
    """

    def run(state: RagState, runtime: Runtime[RagContext]) -> dict[str, Any]:
        started = perf_counter()
        update = function(state, runtime.context)
        step = Step(
            step=function.__name__,
            summary=update.pop("summary"),
            duration_ms=round((perf_counter() - started) * 1000, 1),
        )
        runtime.stream_writer(step)
        return update | {"trace": [*update.get("trace", []), step]}

    # LangGraph reads the signature: "runtime" makes it pass the context, and the type of "state"
    # decides which keys the node receives. functools.wraps would hide the first, so only the name and
    # the state type of the wrapped function are carried over.
    run.__name__ = function.__name__
    run.__annotations__["state"] = get_type_hints(function)["state"]
    return run


def describe(documents: list[Document]) -> str:
    """A short list of titles for the trace."""
    titles = list(dict.fromkeys(doc.metadata["title"] for doc in documents))
    listed = ", ".join(titles[:3]) + (f" and {len(titles) - 3} more" if len(titles) > 3 else "")
    return (
        f"{len(documents)} passage{'s' if len(documents) != 1 else ''} from {listed}"
        if documents
        else "nothing"
    )
