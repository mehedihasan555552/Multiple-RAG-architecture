"""4. Agentic RAG: a loop in which the reasoner decides what to look up next, and when to stop.

Each round it sees the evidence so far and picks a source and a query, or finishes. That allows
questions whose second half depends on the answer to the first.
"""

import operator
from typing import Annotated, Literal

from langgraph.graph import END, START

from apps.reasoning.base import AgentStep
from apps.reasoning.signals import mentions

from ..retrieval import SOURCE_NAMES, fuse, look_up
from ..state import RagContext, RagState, node
from .common import generate, new_graph


class AgenticState(RagState, total=False):
    history: Annotated[list[AgentStep], operator.add]
    next_step: AgentStep


@node
def decide(state: AgenticState, ctx: RagContext) -> dict:
    question, evidence, history = state["question"], state.get("documents", []), state.get("history", [])
    if len(history) >= ctx.options.max_steps:
        step = AgentStep(action="finish", reason=f"Stopped after {len(history)} searches.")
    else:
        # Names found along the way count too: they are often what the next search is about.
        known = " ".join([question, *(doc.page_content for doc in evidence)])
        step = ctx.reasoner.next_step(question, evidence, history, mentions(known, ctx.kb.graph.names))
        if step.action == "search" and any((s.source, s.query) == (step.source, step.query) for s in history):
            step = AgentStep(action="finish", reason="The next search would repeat an earlier one.")
    return {"next_step": step, "summary": step.reason}


def continue_or_finish(state: AgenticState) -> Literal["search", "generate"]:
    return "search" if state["next_step"].action == "search" else "generate"


@node
def search(state: AgenticState, ctx: RagContext) -> dict:
    step = state["next_step"]
    found, outcome = look_up(ctx, step.source, step.query)
    return {
        "documents": fuse([state.get("documents", []), found]),
        "history": [step],
        "summary": f"{SOURCE_NAMES[step.source]} {outcome}",
    }


builder = new_graph(AgenticState)
builder.add_node("decide", decide)
builder.add_node("search", search)
builder.add_node("generate", generate)
builder.add_edge(START, "decide")
builder.add_conditional_edges("decide", continue_or_finish)
builder.add_edge("search", "decide")
builder.add_edge("generate", END)

graph = builder.compile(name="agentic")
