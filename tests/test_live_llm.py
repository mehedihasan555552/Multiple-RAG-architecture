"""One question per architecture with a real language model. Costs money, so it only runs on request:

RAG_LIVE_LLM=anthropic:claude-opus-5-6 uv run pytest -m live
"""

import os

import pytest

from apps.rag.architectures import ARCHITECTURES
from apps.rag.engine import answer_question
from apps.reasoning.llm import LLMReasoner

SPEC = os.environ.get("RAG_LIVE_LLM", "")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not SPEC, reason="RAG_LIVE_LLM is not set"),
    pytest.mark.django_db(databases=["default", "analytics"]),
]

QUESTIONS = {
    "naive": ("How many vacation days do employees get each year?", ["24"]),
    "advanced": ("What is the current EDD threshold for transactions?", ["10,000"]),
    "modular": (
        "How many late deliveries did Nordwind Components have in 2025, and what penalty does its contract set?",
        ["7", "2"],
    ),
    "agentic": (
        "What caused the 14 March payment outage, and who approved the change behind it?",
        ["CHG-4471", "Farida Rahman"],
    ),
    "graph": ("Which products are affected if Kestrel Mining stops deliveries?", ["HX-200", "HX-350"]),
    "corrective": ("What does clause 11.2 say?", ["five years"]),
    "self": ("How long is parental leave?", ["18"]),
    "adaptive": ("Who does Priya Raman report to?", ["Tomas Lindqvist"]),
    "multimodal": ("What was the revenue in Q3 according to the bar chart?", ["193"]),
}


@pytest.fixture(scope="module")
def llm():
    return LLMReasoner(SPEC)


@pytest.mark.parametrize("slug", ARCHITECTURES)
def test_architecture_with_a_real_model(slug, llm):
    question, facts = QUESTIONS[slug]
    run = answer_question(slug, question, reasoner=llm)
    assert run.answered
    assert run.citations
    assert all(fact in run.answer for fact in facts), run.answer


def test_a_real_model_declines_without_evidence(llm):
    assert not answer_question(
        "corrective", "What is the warranty on the HX-900 pump?", reasoner=llm
    ).answered
