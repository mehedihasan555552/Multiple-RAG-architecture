import pytest
from langchain_core.documents import Document

from apps.reasoning.graph_rules import extract_triples


def passage(text, title="Guide", section="", **metadata):
    return Document(text, metadata={"title": title, "section": section, **metadata})


WARRANTY = passage(
    "The HX-200 pump carries a 24 month warranty from the date of delivery.", "HX-200 User Guide", "Warranty"
)
LEAVE = passage(
    "Employees accrue 24 days of paid annual leave per calendar year.", "Employee Handbook", "Annual leave"
)
OUTAGE = passage(
    "The outage was caused by change CHG-4471, which reduced the connection pool.",
    "Incident INC-208",
    "Root cause",
)
CHANGE = passage("CHG-4471 was approved by Farida Rahman on 12 March 2025.", "Change register", "CHG-4471")


def test_answers_quote_the_evidence_and_cite_it(reasoner):
    draft = reasoner.answer("How long is the HX-200 warranty?", [LEAVE, WARRANTY])
    assert draft.answered
    assert draft.text == f"{WARRANTY.page_content} [2]"


def test_similar_product_is_not_mistaken_for_the_one_asked_about(reasoner):
    assert not reasoner.answer("How long is the HX-900 warranty?", [WARRANTY]).answered
    assert reasoner.grade("How long is the HX-900 warranty?", [WARRANTY]) == ["incorrect"]


def test_answer_for_the_second_part_uses_what_the_first_part_revealed(reasoner):
    draft = reasoner.answer(
        "What caused the outage, and who approved the change behind it?", [LEAVE, OUTAGE, CHANGE]
    )
    assert "CHG-4471" in draft.text
    assert "Farida Rahman" in draft.text


def test_missing_parts_are_named(reasoner):
    draft = reasoner.answer(
        "How long is the HX-200 warranty, and who invented the Zephyr engine?", [WARRANTY]
    )
    assert draft.answered
    assert "Not found in the knowledge base" in draft.text


def test_sharing_only_a_name_is_not_an_answer(reasoner):
    plant = passage("The Rotterdam plant opens in May 2026.", "Annual Report 2025", "Outlook")
    assert reasoner.answer("When does the Rotterdam plant open?", [plant]).answered
    assert not reasoner.answer("How many parking spaces does the Rotterdam plant have?", [plant]).answered


def test_answers_in_different_words_are_found(reasoner):
    """The cross-encoder alone misses these. Embedding similarity backs it up."""
    policy = passage(
        "A lost laptop or phone must be reported to the service desk immediately.",
        "Security Policy",
        "Lost devices",
    )
    assert (
        "service desk" in reasoner.answer("What do I do if someone steals my laptop?", [LEAVE, policy]).text
    )
    assert not reasoner.answer("What is the capital of Mongolia?", [LEAVE, policy]).answered


def test_a_clause_is_quoted_in_full_when_asked_for_by_number(reasoner):
    clause = passage(
        "Faults are fixed within four hours. Weekends count.", "Service Agreement", "4.3 Service levels"
    )
    other = passage("As stated in 4.3, faults are fixed quickly.", "Service Agreement", "7.1 Penalties")
    question = "What does clause 4.3 say?"
    assert (
        reasoner.answer(question, [other, clause]).text
        == "Faults are fixed within four hours. [2] Weekends count. [2]"
    )
    assert reasoner.grade(question, [clause]) == ["correct"]
    assert reasoner.critique(question, clause.page_content, [clause]).useful


def test_grades_separate_good_from_useless_evidence(reasoner):
    assert reasoner.grade("How long is the HX-200 warranty?", [WARRANTY, LEAVE]) == ["correct", "incorrect"]


@pytest.mark.parametrize(
    ("answer", "supported"),
    [
        ("The HX-200 pump carries a 24 month warranty. [1]", True),
        ("The HX-200 pump carries a 36 month warranty. [1]", False),
        ("The warranty is handled by Brunel Insurance. [1]", False),
        ("Customers may also request free training sessions abroad every summer. [1]", False),
    ],
)
def test_critique_catches_claims_without_support(reasoner, answer, supported):
    assert reasoner.critique("How long is the HX-200 warranty?", answer, [WARRANTY]).supported is supported


def test_critique_catches_answers_to_a_different_question(reasoner):
    assert not reasoner.critique("How long is the HX-200 warranty?", LEAVE.page_content, [LEAVE]).useful


def test_rewriting_removes_courtesy_and_expands_abbreviations(reasoner):
    [query] = reasoner.rewrite(
        "Could you please tell me the EDD threshold?", {"EDD": "Enhanced Due Diligence"}
    )
    assert query == "the EDD threshold? (Enhanced Due Diligence)"


@pytest.mark.parametrize(
    ("question", "filters"),
    [
        ("What is the current policy?", {"status": "current"}),
        ("What did the 2022 edition say?", {"year": 2022}),
        ("How did it change between 2022 and 2025?", {}),
        ("Which banking rules apply?", {"domain": "banking"}),
        ("What did the 1999 edition say?", {}),
    ],
)
def test_filters_are_chosen_only_when_stated(reasoner, question, filters):
    facets = {"year": {2022, 2025}, "status": {"current", "superseded"}, "domain": {"banking", "legal"}}
    assert reasoner.choose_filters(question, facets) == filters


def test_general_knowledge_needs_a_language_model(reasoner):
    draft = reasoner.answer_directly("Why is the sky blue?")
    assert not draft.answered
    assert "RAG_LLM" in draft.text


def test_relationships_are_extracted_with_direction_and_detail():
    text = (
        "Kestrel Mining supplies cobalt to Nordwind Components. Corvid Metals is 62 percent owned by Borealis Shipping. "
        "The MC-7 controller is used in the HX-200 pump and the HX-350 pump. Elena Marsh is a director of Acme Holdings. "
        "Pumps are supplied in crates."
    )
    found = [(t.subject, t.relation, t.object, t.detail) for t in extract_triples(text)]
    assert found == [
        ("Kestrel Mining", "SUPPLIES", "Nordwind Components", "cobalt"),
        ("Borealis Shipping", "OWNS", "Corvid Metals", "62 percent"),
        ("MC-7", "USED_IN", "HX-200", ""),
        ("MC-7", "USED_IN", "HX-350", ""),
        ("Elena Marsh", "DIRECTOR_OF", "Acme Holdings", ""),
    ]
