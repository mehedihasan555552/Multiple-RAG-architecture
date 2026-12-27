"""6. Corrective RAG (CRAG): grade what was retrieved and repair it before answering.

Good evidence is cleaned up and used. Doubtful evidence is complemented by a wider search. Useless
evidence is thrown away and replaced. If nothing survives, the system says so.
"""

from typing import Literal

from langgraph.graph import END, START

from apps.reasoning.base import Grade

from ..retrieval import compress, fuse, rerank, search_hybrid
from ..state import RagContext, RagState, describe, node
from ..web import search_web
from .common import generate, new_graph


class CorrectiveState(RagState, total=False):
    verdict: Grade
    corrected: bool


@node
def retrieve(state: CorrectiveState, ctx: RagContext) -> dict:
    documents = ctx.kb.vector_search(state["question"], ctx.options.top_k, ctx.options.filters)
    return {
        "documents": documents,
        "corrected": False,
        "summary": f"Vector search found {describe(documents)}.",
    }


@node
def grade(state: CorrectiveState, ctx: RagContext) -> dict:
    """Judge every passage. The verdict on the whole set follows the thresholds of the CRAG paper."""
    documents = state["documents"]
    grades = ctx.reasoner.grade(state["question"], documents)
    verdict: Grade = next((level for level in ("correct", "ambiguous") if level in grades), "incorrect")
    kept = [doc for doc, level in zip(documents, grades, strict=True) if level != "incorrect"]
    counted = ", ".join(f"{grades.count(level)} {level}" for level in ("correct", "ambiguous", "incorrect"))
    return {"documents": kept, "verdict": verdict, "summary": f"{counted}. Verdict: {verdict}."}


def needs_correction(state: CorrectiveState) -> Literal["correct", "refine"]:
    return "refine" if state["verdict"] == "correct" or state["corrected"] else "correct"


@node
def correct(state: CorrectiveState, ctx: RagContext) -> dict:
    """Search again with rewritten queries, exact words and, when configured, the web."""
    queries = ctx.reasoner.rewrite(state["question"], ctx.kb.glossary)
    found = [search_hybrid(ctx, queries, ctx.options.candidates, ctx.options.filters)]
    web = search_web(state["question"])
    documents = rerank(queries, fuse([state["documents"], *found, web]), ctx.options.top_k + len(queries) - 1)
    extra = f", including {len(web)} web results" if web else ""
    return {
        "documents": documents,
        "corrected": True,
        "summary": f"Searched again and kept {describe(documents)}{extra}.",
    }


@node
def refine(state: CorrectiveState, ctx: RagContext) -> dict:
    """Knowledge refinement: keep only the sentences that matter."""
    documents, share = compress([state["question"]], state["documents"])
    return {
        "documents": documents,
        "summary": f"Kept {share:.0%} of the text." if documents else "No evidence left.",
    }


builder = new_graph(CorrectiveState)
builder.add_node("retrieve", retrieve)
builder.add_node("grade", grade)
builder.add_node("correct", correct)
builder.add_node("refine", refine)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges("grade", needs_correction)
builder.add_edge("correct", "grade")
builder.add_edge("refine", "generate")
builder.add_edge("generate", END)

graph = builder.compile(name="corrective")
