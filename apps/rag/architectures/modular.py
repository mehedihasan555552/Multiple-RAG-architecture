"""3. Modular RAG: independent retrieval modules, combined per question and run in parallel.

A planner picks from vector search, keyword search, SQL and the knowledge graph. Every module returns
the same kind of passage, so new ones plug in through ``retrieval.SOURCES``.
"""

import operator
from typing import Annotated

from langchain_core.documents import Document
from langgraph.graph import END, START
from langgraph.types import Send

from apps.reasoning.base import ModuleCall

from .. import retrieval
from ..state import RagContext, RagState, describe, node
from .common import generate, new_graph


class ModularState(RagState, total=False):
    calls: list[ModuleCall]
    call: ModuleCall
    results: Annotated[list[list[Document]], operator.add]


@node
def plan(state: ModularState, ctx: RagContext) -> dict:
    question = state["question"]
    calls = ctx.reasoner.plan_modules(question, ctx.kb.graph.link(question), ctx.options.modules)
    used = ", ".join(dict.fromkeys(call.module for call in calls))
    return {"calls": calls, "summary": f"Combining {used}."}


def run_in_parallel(state: ModularState) -> list[Send]:
    return [Send("run_module", {"call": call}) for call in state["calls"]]


@node
def run_module(state: ModularState, ctx: RagContext) -> dict:
    call = state["call"]
    found, outcome = retrieval.look_up(ctx, call.module, call.query)
    return {
        "results": [found],
        "summary": f'{retrieval.SOURCE_NAMES[call.module]} for "{call.query}" {outcome}',
    }


@node
def fuse(state: ModularState, ctx: RagContext) -> dict:
    # Fusion puts the best result of every module first, so two rounds per module cover them all.
    documents = retrieval.fuse(state["results"])[: max(ctx.options.top_k, 2 * len(state["results"]))]
    return {"documents": documents, "summary": f"Merged into {describe(documents)}."}


builder = new_graph(ModularState)
builder.add_node("plan", plan)
builder.add_node("run_module", run_module)
builder.add_node("fuse", fuse)
builder.add_node("generate", generate)
builder.add_edge(START, "plan")
builder.add_conditional_edges("plan", run_in_parallel, ["run_module"])
builder.add_edge("run_module", "fuse")
builder.add_edge("fuse", "generate")
builder.add_edge("generate", END)

graph = builder.compile(name="modular")
