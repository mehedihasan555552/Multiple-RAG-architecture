"""2. Advanced RAG: improve the query before retrieval and the results after it.

Query rewriting, metadata filtering, hybrid search, reranking and context compression, in that order.
"""

from langchain_core.documents import Document
from langgraph.graph import END, START

from .. import retrieval
from ..state import RagContext, RagState, describe, node
from .common import generate, new_graph


class AdvancedState(RagState, total=False):
    queries: list[str]
    filters: dict[str, str | int]
    candidates: list[Document]


@node
def rewrite_query(state: AdvancedState, ctx: RagContext) -> dict:
    queries = ctx.reasoner.rewrite(state["question"], ctx.kb.glossary)
    return {"queries": queries, "summary": f"Searching for: {' | '.join(queries)}"}


@node
def choose_filters(state: AdvancedState, ctx: RagContext) -> dict:
    filters = dict(ctx.options.filters) or ctx.reasoner.choose_filters(state["question"], ctx.kb.facets)
    stated = ", ".join(f"{key} = {value}" for key, value in filters.items())
    return {
        "filters": filters,
        "summary": f"Only documents with {stated}." if filters else "No filter applies.",
    }


@node
def hybrid_search(state: AdvancedState, ctx: RagContext) -> dict:
    queries, filters = state["queries"], state["filters"]
    found = retrieval.search_hybrid(ctx, queries, ctx.options.candidates, filters)
    summary = f"Vector and keyword search found {len(found)} candidates."
    if filters and not ctx.options.filters and len(found) < ctx.options.top_k:
        # A filter that the reasoner guessed must not hide the answer. One the caller set stays.
        found = retrieval.search_hybrid(ctx, queries, ctx.options.candidates)
        summary = f"The filter left too little, so it was dropped. Found {len(found)} candidates."
    return {"candidates": found, "summary": summary}


@node
def rerank(state: AdvancedState, ctx: RagContext) -> dict:
    # One slot per query on top of the usual number, so that every part of a question is covered.
    k = ctx.options.top_k + len(state["queries"]) - 1
    documents = retrieval.rerank(state["queries"], state["candidates"], k)
    return {"documents": documents, "summary": f"Kept {describe(documents)}."}


@node
def compress(state: AdvancedState, ctx: RagContext) -> dict:
    documents, share = retrieval.compress(state["queries"], state["documents"])
    return {"documents": documents, "summary": f"Kept {share:.0%} of the text."}


builder = new_graph(AdvancedState)
builder.add_node("rewrite_query", rewrite_query)
builder.add_node("choose_filters", choose_filters)
builder.add_node("hybrid_search", hybrid_search)
builder.add_node("rerank", rerank)
builder.add_node("compress", compress)
builder.add_node("generate", generate)
builder.add_edge(START, "rewrite_query")
builder.add_edge("rewrite_query", "choose_filters")
builder.add_edge("choose_filters", "hybrid_search")
builder.add_edge("hybrid_search", "rerank")
builder.add_edge("rerank", "compress")
builder.add_edge("compress", "generate")
builder.add_edge("generate", END)

graph = builder.compile(name="advanced")
