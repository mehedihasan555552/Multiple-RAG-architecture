"""9. Multimodal RAG: evidence from text, tables, charts, diagrams, scans, audio and video.

Every format is turned into searchable text during ingestion and keeps a pointer to its origin: a page,
a timestamp or the picture itself. Kinds of content are searched separately, because a short chart
description would otherwise lose against long prose.
"""

import operator
from typing import Annotated, Literal

from langchain_core.documents import Document
from langgraph.graph import END, START
from langgraph.types import Send

from apps.reasoning.local import IRRELEVANT

from ..retrieval import fuse, rerank, search_keyword, search_vector
from ..state import RagContext, RagState, describe, node
from .common import generate, new_graph


class MultimodalState(RagState, total=False):
    modalities: list[str]
    modality: str
    results: Annotated[list[list[Document]], operator.add]


@node
def choose_modalities(state: MultimodalState, ctx: RagContext) -> dict:
    available = sorted(ctx.kb.facets.get("modality", ()))
    modalities = ctx.reasoner.choose_modalities(state["question"], available)
    everything = len(modalities) == len(available)
    return {
        "modalities": modalities,
        "summary": "Searching every format." if everything else f"Searching {', '.join(modalities)}.",
    }


def search_each(state: MultimodalState) -> list[Send]:
    return [
        Send("search_modality", {"question": state["question"], "modality": m}) for m in state["modalities"]
    ]


@node
def search_modality(state: MultimodalState, ctx: RagContext) -> dict:
    filters = {**ctx.options.filters, "modality": state["modality"]}
    k = ctx.options.top_k
    found = fuse([search(ctx, state["question"], k, filters) for search in (search_vector, search_keyword)])
    return {"results": [found], "summary": f"{state['modality']}: {describe(found)}."}


@node
def rank(state: MultimodalState, ctx: RagContext) -> dict:
    documents = rerank([state["question"]], fuse(state["results"]), ctx.options.top_k)
    return {"documents": documents, "summary": f"Best evidence: {describe(documents)}."}


def good_enough(state: MultimodalState) -> Literal["generate", "widen"]:
    """The question may say "chart" while the answer is only in the text."""
    best = max((doc.metadata["score"] for doc in state["documents"]), default=IRRELEVANT)
    return "generate" if best > IRRELEVANT else "widen"


@node
def widen(state: MultimodalState, ctx: RagContext) -> dict:
    found = ctx.kb.vector_search(state["question"], ctx.options.candidates, ctx.options.filters)
    documents = rerank([state["question"]], fuse([state["documents"], found]), ctx.options.top_k)
    return {
        "documents": documents,
        "summary": f"Nothing convincing there. Searched all formats: {describe(documents)}.",
    }


builder = new_graph(MultimodalState)
builder.add_node("choose_modalities", choose_modalities)
builder.add_node("search_modality", search_modality)
builder.add_node("rank", rank)
builder.add_node("widen", widen)
builder.add_node("generate", generate)
builder.add_edge(START, "choose_modalities")
builder.add_conditional_edges("choose_modalities", search_each, ["search_modality"])
builder.add_edge("search_modality", "rank")
builder.add_conditional_edges("rank", good_enough)
builder.add_edge("widen", "generate")
builder.add_edge("generate", END)

graph = builder.compile(name="multimodal")
