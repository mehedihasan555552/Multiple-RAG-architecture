import pytest

pytestmark = pytest.mark.django_db


def titles(passages):
    return [p.metadata["title"] for p in passages]


def paths(kb, question, hops=3):
    return [p.page_content for p in kb.graph.search(question, hops)]


def test_vector_search_finds_different_wording(kb):
    best = kb.vector_search("time off after having a baby", 1)[0]
    assert best.metadata["section"] == "Parental leave"
    assert 0 < best.metadata["score"] <= 1


def test_keyword_search_finds_exact_references(kb):
    assert kb.keyword_search("What does section 14.2 say?", 1)[0].metadata["section"].startswith("14.2 ")
    assert kb.keyword_search("CHG-4475", 1)[0].metadata["section"] == "CHG-4475"
    assert kb.keyword_search("the of and", 5) == []


@pytest.mark.parametrize("search", ["vector_search", "keyword_search"])
def test_filters_restrict_both_searches(kb, search):
    found = getattr(kb, search)(
        "enhanced due diligence transactions", 10, {"domain": "banking", "year": 2022}
    )
    assert found
    assert set(titles(found)) == {"Verden Bank Customer Due Diligence Policy 2022"}


def test_graph_recognises_entities_by_full_and_first_name(kb):
    assert kb.graph.link("How is Acme Holdings tied to Elena Marsh?") == ["Acme Holdings", "Elena Marsh"]
    assert kb.graph.link("Who does Priya report to?") == ["Priya Raman"]
    assert kb.graph.link("What is the weather like?") == []


def test_graph_follows_several_hops_downstream(kb):
    summary, *chains = paths(kb, "Which products are affected if Kestrel Mining stops deliveries?")
    assert summary == "Product linked to Kestrel Mining: HX-200, HX-350."
    assert any("Kestrel Mining supplies Nordwind Components (cobalt)" in c and "HX-200" in c for c in chains)
    assert not any("HX-500" in c for c in chains)


def test_graph_connects_two_entities_across_documents(kb):
    found = paths(kb, "How is ACC-1042 connected to ACC-7731?")
    assert "ACC-3310" in found[0]  # the direct money trail comes first
    assert any("14 Quay Street" in path for path in found)  # and the shared address is found as well


def test_graph_finds_what_entities_share(kb):
    assert paths(kb, "Which accounts share a device with ACC-1042?") == [
        "ACC-1042 uses device DEV-88. ACC-5520 uses device DEV-88."
    ]


def test_graph_keeps_to_the_relationship_that_was_asked_for(kb):
    found = " ".join(paths(kb, "Who ultimately controls Corvid Metals?"))
    assert "Elena Marsh owns Acme Holdings (80 percent)" in found
    assert "director" not in found


def test_graph_prefers_chains_of_the_asked_relationship(kb):
    assert paths(kb, "Who is the manager of Priya Raman's manager?") == [
        "Priya Raman reports to Tomas Lindqvist. Tomas Lindqvist reports to Ingrid Solheim."
    ]


def test_graph_passages_point_to_their_sources(kb):
    [chain] = kb.graph.search("Which accounts share a device with ACC-1042?", 3)
    assert {kb.passages[i].metadata["title"] for i in chain.metadata["chunk_ids"]} == {
        "Fraud Case File FR-27"
    }
