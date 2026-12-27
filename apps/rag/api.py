"""Asking questions, following a run live, comparing architectures and reading past runs."""

import asyncio
from collections.abc import Iterator
from typing import Annotated, Literal

import msgspec
from django_bolt import Router
from django_bolt.concurrency import sync_to_thread
from django_bolt.middleware import rate_limit
from django_bolt.params import Query
from django_bolt.responses import EventSourceResponse, ServerSentEvent

from apps.core.errors import DomainError, NotFoundError
from apps.core.security import route_protection
from apps.knowledge.base import load_knowledge_base
from apps.reasoning.base import Source

from .architectures import ARCHITECTURES, Architecture, get_architecture
from .engine import answer_question, stream_answer
from .models import QueryRun
from .state import Options

router = Router(tags=["RAG"], **route_protection())

Slug = Literal[
    "naive", "advanced", "modular", "agentic", "graph", "corrective", "self", "adaptive", "multimodal"
]
QuestionText = Annotated[
    str, msgspec.Meta(min_length=1, max_length=2000, examples=["Who does Priya Raman report to?"])
]


class Question(msgspec.Struct):
    question: QuestionText
    collection: str = "demo"
    top_k: Annotated[int, msgspec.Meta(ge=1, le=20, description="Passages given to the reasoner")] = 4
    filters: Annotated[
        dict[str, str | int],
        msgspec.Meta(description="Metadata that passages must have", examples=[{"year": 2025}]),
    ] = {}
    modules: Annotated[
        list[Source], msgspec.Meta(min_length=1, description="Modules that Modular RAG may combine")
    ] = msgspec.field(default_factory=lambda: list(Options().modules))


class Comparison(msgspec.Struct):
    question: QuestionText
    architectures: Annotated[list[Slug], msgspec.Meta(min_length=1, max_length=9)] = msgspec.field(
        default_factory=lambda: list(ARCHITECTURES)
    )
    collection: str = "demo"


class Citation(msgspec.Struct, omit_defaults=True):
    number: int
    title: str
    excerpt: str
    section: str = ""
    source: str = ""
    modality: str = ""
    retriever: str = ""
    document_id: int | None = None
    page: int | None = None
    start: float | None = None
    end: float | None = None
    sql: str | None = None
    path: list[str] | None = None


class TraceStep(msgspec.Struct):
    step: str
    summary: str
    duration_ms: float


class Answer(msgspec.Struct):
    id: int
    architecture: str
    question: str
    answer: str
    answered: Annotated[bool, msgspec.Meta(description="False when there was not enough evidence")]
    route: Annotated[str, msgspec.Meta(description="Strategy chosen by Adaptive RAG, otherwise empty")]
    citations: list[Citation]
    trace: list[TraceStep]
    reasoner: str
    duration_ms: int


class ArchitectureOut(msgspec.Struct):
    slug: str
    name: str
    best_for: str
    how: str
    use_cases: list[str]
    diagram: Annotated[str, msgspec.Meta(description="The LangGraph graph as Mermaid source")]


@router.get("/architectures")
async def list_architectures() -> list[ArchitectureOut]:
    """List the nine architectures with their purpose and a diagram of each graph."""
    return [_architecture_out(a) for a in ARCHITECTURES.values()]


@router.get("/architectures/{architecture}")
async def show_architecture(architecture: str) -> ArchitectureOut:
    """Describe one architecture."""
    return _architecture_out(get_architecture(architecture))


@router.post("/rag/{architecture}/query")
@rate_limit(rps=5, burst=20)
async def query(architecture: str, body: Question) -> Answer:
    """Answer a question with one architecture.

    Returns the answer with citations and a trace of every step the graph took.
    """
    # The run is CPU work and may wait for a language model, so it must not sit on the event loop.
    run = await sync_to_thread(
        answer_question, architecture, body.question, collection=body.collection, options=_options(body)
    )
    return _answer(run)


@router.post("/rag/{architecture}/stream")
@rate_limit(rps=5, burst=20)
async def stream(architecture: str, body: Question) -> EventSourceResponse:
    """Answer a question and send every step as a server-sent event while the graph runs.

    Events: `step` for each finished node, then one `answer`, or `error` if the run fails.
    """
    # Checked before the response starts, because the status code cannot change afterwards.
    get_architecture(architecture)
    await sync_to_thread(load_knowledge_base, body.collection)

    def events() -> Iterator[ServerSentEvent]:
        try:
            for item in stream_answer(
                architecture, body.question, collection=body.collection, options=_options(body)
            ):
                if isinstance(item, QueryRun):
                    yield ServerSentEvent(event="answer", data=msgspec.to_builtins(_answer(item)))
                else:
                    yield ServerSentEvent(event="step", data=item)
        except DomainError as exc:
            yield ServerSentEvent(event="error", data={"detail": str(exc)})

    return EventSourceResponse(events())


@router.post("/compare")
@rate_limit(rps=1, burst=5)
async def compare(body: Comparison) -> list[Answer]:
    """Ask several architectures the same question, side by side."""
    slugs = list(dict.fromkeys(body.architectures))
    runs = await asyncio.gather(
        *(sync_to_thread(answer_question, slug, body.question, collection=body.collection) for slug in slugs)
    )
    return [_answer(run) for run in runs]


@router.get("/runs")
async def list_runs(architecture: str = "", limit: Annotated[int, Query(ge=1, le=100)] = 20) -> list[Answer]:
    """List past runs, newest first."""
    runs = QueryRun.objects.filter(architecture=architecture) if architecture else QueryRun.objects.all()
    return [_answer(run) async for run in runs[:limit]]


@router.get("/runs/{run_id}")
async def show_run(run_id: int) -> Answer:
    """Show one past run."""
    run = await QueryRun.objects.filter(pk=run_id).afirst()
    if run is None:
        raise NotFoundError(f"There is no run with the id {run_id}.")
    return _answer(run)


def _options(body: Question) -> Options:
    return Options(top_k=body.top_k, filters=body.filters, modules=tuple(dict.fromkeys(body.modules)))


def _answer(run: QueryRun) -> Answer:
    return Answer(
        id=run.pk,
        architecture=run.architecture,
        question=run.question,
        answer=run.answer,
        answered=run.answered,
        route=run.route,
        citations=msgspec.convert(run.citations, list[Citation]),
        trace=msgspec.convert(run.trace, list[TraceStep]),
        reasoner=run.reasoner,
        duration_ms=run.duration_ms,
    )


def _architecture_out(a: Architecture) -> ArchitectureOut:
    return ArchitectureOut(
        a.slug, a.name, a.best_for, a.how, list(a.use_cases), a.graph.get_graph().draw_mermaid()
    )
