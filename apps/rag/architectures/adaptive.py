"""8. Adaptive RAG: classify the question, then use the cheapest strategy that can answer it.

Simple question -> direct answer. Document question -> vector RAG. Exact reference -> keyword search.
Comparison, several parts or figures from the database -> Agentic RAG. Relationships -> Graph RAG.
"""

from langgraph.graph import END, START
from langgraph.graph.state import CompiledStateGraph

from apps.analytics.query import catalog
from apps.reasoning.base import Route

from ..state import RagContext, RagState, describe, node
from . import agentic, graph_rag, naive
from .common import generate, new_graph

# The node that carries out each strategy. A node cannot be called "graph", because Mermaid reserves
# that word and could not draw it.
NODES = {
    "direct": "direct",
    "vector": "vector_rag",
    "keyword": "keyword",
    "agentic": "agentic_rag",
    "graph": "graph_rag",
}


class AdaptiveState(RagState, total=False):
    route: Route


@node
def classify(state: AdaptiveState, ctx: RagContext) -> dict:
    question = state["question"]
    route = ctx.reasoner.route(question, ctx.kb.graph.link(question), catalog())
    return {"route": route, "summary": f"Route: {route.strategy}. {route.reason}"}


def follow_route(state: AdaptiveState) -> str:
    return state["route"].strategy


@node
def direct(state: AdaptiveState, ctx: RagContext) -> dict:
    return {
        "documents": [],
        "draft": ctx.reasoner.answer_directly(state["question"]),
        "summary": "Answered without documents.",
    }


@node
def keyword(state: AdaptiveState, ctx: RagContext) -> dict:
    documents = ctx.kb.keyword_search(state["question"], ctx.options.top_k, ctx.options.filters)
    return {"documents": documents, "summary": f"Keyword search found {describe(documents)}."}


def delegate(name: str, architecture: CompiledStateGraph):
    """Run another architecture as one step. Its own trace is kept, so the full path stays visible."""

    def run(state: AdaptiveState, ctx: RagContext) -> dict:
        result = architecture.invoke({"question": state["question"]}, context=ctx)
        return {
            "documents": result["documents"],
            "draft": result["draft"],
            "trace": result["trace"],
            "summary": f"Finished {architecture.name} RAG.",
        }

    run.__name__ = name
    return node(run)


builder = new_graph(AdaptiveState)
builder.add_node("classify", classify)
builder.add_node("direct", direct)
builder.add_node("keyword", keyword)
builder.add_node("generate", generate)
builder.add_node("vector_rag", delegate("vector_rag", naive.graph))
builder.add_node("agentic_rag", delegate("agentic_rag", agentic.graph))
builder.add_node("graph_rag", delegate("graph_rag", graph_rag.graph))
builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", follow_route, NODES)
builder.add_edge("keyword", "generate")
for finished in ("direct", "vector_rag", "agentic_rag", "graph_rag", "generate"):
    builder.add_edge(finished, END)

graph = builder.compile(name="adaptive")
