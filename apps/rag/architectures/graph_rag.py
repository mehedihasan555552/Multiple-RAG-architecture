"""5. Graph RAG: follow relationships between entities instead of comparing texts.

Answers questions that no single passage states, such as which products a raw material supplier
affects three steps down the chain. Falls back to text search when no known entity is mentioned.
"""

from typing import Literal

from langgraph.graph import END, START

from ..retrieval import rerank, search_graph
from ..state import RagContext, RagState, describe, node
from .common import generate, new_graph


class GraphState(RagState, total=False):
    entities: list[str]


@node
def link_entities(state: GraphState, ctx: RagContext) -> dict:
    entities = ctx.kb.graph.link(state["question"])
    return {
        "entities": entities,
        "summary": f"Recognised {', '.join(entities)}." if entities else "No known entity is mentioned.",
    }


def has_entities(state: GraphState) -> Literal["traverse", "search_text"]:
    return "traverse" if state["entities"] else "search_text"


@node
def traverse(state: GraphState, ctx: RagContext) -> dict:
    paths = search_graph(ctx, state["question"], ctx.options.top_k + 2)
    return {"documents": paths, "summary": f"Followed relationships and kept {len(paths)} paths."}


@node
def add_sources(state: GraphState, ctx: RagContext) -> dict:
    """Append the passages that state the relationships, so that every hop can be checked."""
    paths = state["documents"]
    ids = dict.fromkeys(i for path in paths for i in path.metadata["chunk_ids"])
    passages = [ctx.kb.passages[i] for i in ids if i in ctx.kb.passages]
    sources = rerank([state["question"]], passages, ctx.options.top_k)
    return {"documents": paths + sources, "summary": f"Added {describe(sources)}."}


@node
def search_text(state: GraphState, ctx: RagContext) -> dict:
    documents = ctx.kb.vector_search(state["question"], ctx.options.top_k, ctx.options.filters)
    return {"documents": documents, "summary": f"Searched the text instead and found {describe(documents)}."}


builder = new_graph(GraphState)
builder.add_node("link_entities", link_entities)
builder.add_node("traverse", traverse)
builder.add_node("add_sources", add_sources)
builder.add_node("search_text", search_text)
builder.add_node("generate", generate)
builder.add_edge(START, "link_entities")
builder.add_conditional_edges("link_entities", has_entities)
builder.add_edge("traverse", "add_sources")
builder.add_edge("add_sources", "generate")
builder.add_edge("search_text", "generate")
builder.add_edge("generate", END)

graph = builder.compile(name="graph")
