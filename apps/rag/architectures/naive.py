"""1. Naive RAG: embed the question, take the nearest passages, answer.

The baseline. Fast and easy to reason about, and enough when questions are worded like the documents.
"""

from langgraph.graph import END, START

from ..state import RagContext, RagState, describe, node
from .common import generate, new_graph


@node
def retrieve(state: RagState, ctx: RagContext) -> dict:
    documents = ctx.kb.vector_search(state["question"], ctx.options.top_k, ctx.options.filters)
    return {"documents": documents, "summary": f"Vector search found {describe(documents)}."}


builder = new_graph()
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)

graph = builder.compile(name="naive")
