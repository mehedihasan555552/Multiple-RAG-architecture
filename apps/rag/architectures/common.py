"""Nodes and shortcuts that several architectures share."""

from langgraph.graph import StateGraph

from ..state import RagContext, RagState, node


def new_graph(state_schema: type = RagState) -> StateGraph:
    return StateGraph(state_schema, context_schema=RagContext)


@node
def generate(state: RagState, ctx: RagContext) -> dict:
    """Write the answer from the evidence collected so far."""
    draft = ctx.reasoner.answer(state["question"], state.get("documents", []))
    summary = "Answered from the evidence." if draft.answered else "The evidence does not contain the answer."
    return {"draft": draft, "summary": summary}
