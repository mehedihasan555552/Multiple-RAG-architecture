"""7. Self-RAG: the system questions itself at every stage.

Is retrieval needed at all? Is each passage relevant? Is the drafted answer supported and useful?
Unsupported drafts are rewritten, unhelpful ones trigger a new search, and after too many failures
the system declines instead of guessing.
"""

from typing import Literal

from langgraph.graph import END, START
from langgraph.runtime import Runtime

from apps.reasoning.base import NOT_FOUND, Critique, Decision, Draft

from ..retrieval import rerank, search_hybrid
from ..state import RagContext, RagState, describe, node
from .common import new_graph


class SelfRagState(RagState, total=False):
    need: Decision
    queries: list[str]
    critique: Critique
    searches: int
    drafts: int


@node
def assess_need(state: SelfRagState, ctx: RagContext) -> dict:
    need = ctx.reasoner.needs_retrieval(state["question"])
    return {"need": need, "queries": [state["question"]], "searches": 0, "drafts": 0, "summary": need.reason}


def retrieval_needed(state: SelfRagState) -> Literal["retrieve", "answer_directly"]:
    return "retrieve" if state["need"].value else "answer_directly"


@node
def answer_directly(state: SelfRagState, ctx: RagContext) -> dict:
    return {
        "documents": [],
        "draft": ctx.reasoner.answer_directly(state["question"]),
        "summary": "Answered without documents.",
    }


@node
def retrieve(state: SelfRagState, ctx: RagContext) -> dict:
    options, queries = ctx.options, state["queries"]
    if state["searches"] == 0:
        documents = ctx.kb.vector_search(state["question"], options.top_k, options.filters)
    else:
        found = search_hybrid(ctx, queries, options.candidates, options.filters)
        documents = rerank(queries, found, options.top_k + len(queries) - 1)
    return {
        "documents": documents,
        "searches": state["searches"] + 1,
        "summary": f"Found {describe(documents)}.",
    }


@node
def filter_relevant(state: SelfRagState, ctx: RagContext) -> dict:
    grades = ctx.reasoner.grade(state["question"], state["documents"])
    relevant = [doc for doc, level in zip(state["documents"], grades, strict=True) if level != "incorrect"]
    return {"documents": relevant, "summary": f"{len(relevant)} of {len(grades)} passages are relevant."}


def found_evidence(
    state: SelfRagState, runtime: Runtime[RagContext]
) -> Literal["generate", "rewrite", "decline"]:
    if state["documents"]:
        return "generate"
    return "rewrite" if state["searches"] < runtime.context.options.max_attempts else "decline"


@node
def rewrite(state: SelfRagState, ctx: RagContext) -> dict:
    queries = ctx.reasoner.rewrite(state["question"], ctx.kb.glossary)
    return {"queries": queries, "summary": f"Trying again with: {' | '.join(queries)}"}


@node
def generate(state: SelfRagState, ctx: RagContext) -> dict:
    previous = state.get("critique")
    feedback = previous.reason if previous else ""
    draft = ctx.reasoner.answer(state["question"], state["documents"], feedback=feedback)
    return {"draft": draft, "drafts": state["drafts"] + 1, "summary": f"Draft {state['drafts'] + 1} written."}


@node
def critique(state: SelfRagState, ctx: RagContext) -> dict:
    draft = state["draft"]
    if not draft.answered:
        verdict = Critique(supported=True, useful=False, reason="The draft does not answer the question.")
    else:
        verdict = ctx.reasoner.critique(state["question"], draft.text, state["documents"])
    label = f"{'supported' if verdict.supported else 'not supported'}, {'useful' if verdict.useful else 'not useful'}"
    return {"critique": verdict, "summary": f"{label.capitalize()}. {verdict.reason}"}


def after_critique(
    state: SelfRagState, runtime: Runtime[RagContext]
) -> Literal["generate", "rewrite", "decline", "__end__"]:
    verdict, limit = state["critique"], runtime.context.options.max_attempts
    if verdict.supported and verdict.useful:
        return END
    if not verdict.supported and state["drafts"] < limit:
        return "generate"
    if not verdict.useful and state["searches"] < limit:
        return "rewrite"
    return "decline"


@node
def decline(state: SelfRagState, ctx: RagContext) -> dict:
    return {
        "documents": [],
        "draft": Draft(answered=False, text=NOT_FOUND),
        "summary": "Declined to answer without support.",
    }


builder = new_graph(SelfRagState)
builder.add_node("assess_need", assess_need)
builder.add_node("answer_directly", answer_directly)
builder.add_node("retrieve", retrieve)
builder.add_node("filter_relevant", filter_relevant)
builder.add_node("rewrite", rewrite)
builder.add_node("generate", generate)
builder.add_node("critique", critique)
builder.add_node("decline", decline)
builder.add_edge(START, "assess_need")
builder.add_conditional_edges("assess_need", retrieval_needed)
builder.add_edge("answer_directly", END)
builder.add_edge("retrieve", "filter_relevant")
builder.add_conditional_edges("filter_relevant", found_evidence)
builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", "critique")
builder.add_conditional_edges("critique", after_critique)
builder.add_edge("decline", END)

graph = builder.compile(name="self")
