"""What sets each architecture apart: the features named in the brief and the paths through each graph.

Where a path depends on a model misbehaving, a scripted reasoner plays that part.
"""

import httpx
import pytest

from apps.rag import web
from apps.rag.engine import answer_question
from apps.rag.retrieval import compress, fuse, rerank
from apps.rag.state import Options
from apps.reasoning.base import NOT_FOUND, AgentStep, Decision, Draft
from apps.reasoning.local import LocalReasoner

pytestmark = pytest.mark.django_db(databases=["default", "analytics"])


def steps(run):
    return [entry["step"] for entry in run.trace]


def summary_of(run, step):
    return next(entry["summary"] for entry in run.trace if entry["step"] == step)


# --- 1. Naive -------------------------------------------------------------------------------------


def test_naive_retrieves_then_generates():
    run = answer_question("naive", "How long is parental leave?")
    assert steps(run) == ["retrieve", "generate"]
    assert run.citations[0]["title"] == "Halcyon Employee Handbook"


# --- 2. Advanced ----------------------------------------------------------------------------------


def test_advanced_rewrites_the_query_with_the_glossary():
    run = answer_question("advanced", "Could you tell me when EDD is required?")
    assert "Enhanced Due Diligence" in summary_of(run, "rewrite_query")


def test_advanced_filters_by_what_the_question_states():
    current = answer_question("advanced", "What is the current EDD threshold for transactions?")
    older = answer_question("advanced", "What was the EDD threshold for transactions in the 2022 policy?")
    assert "10,000 euros" in current.answer
    assert "15,000 euros" in older.answer


def test_advanced_drops_a_guessed_filter_that_leaves_nothing_but_keeps_one_the_caller_set():
    class WrongFilter(LocalReasoner):
        def choose_filters(self, question, facets):
            return {"domain": "banking", "doc_type": "case"}

    question = "How long is parental leave?"
    guessed = answer_question("advanced", question, reasoner=WrongFilter(), options=Options(top_k=5))
    assert "dropped" in summary_of(guessed, "hybrid_search")
    assert "18 weeks" in guessed.answer
    demanded = answer_question("advanced", question, options=Options(filters={"domain": "banking"}))
    assert not demanded.answered


def test_hybrid_fusion_rewards_agreement_between_rankings(kb):
    a, b, c = list(kb.passages.values())[:3]
    assert fuse([[a, b], [b, c]])[0] is b


def test_reranking_puts_the_passage_that_answers_first(kb):
    question = "How long are invoices kept?"
    candidates = kb.vector_search(question, 12)
    ranked = rerank([question], candidates, 12)
    assert ranked[0].metadata["section"] == "Data retention"
    scores = [doc.metadata["score"] for doc in ranked]
    assert scores == sorted(scores, reverse=True)


def test_compression_keeps_what_is_needed_and_drops_the_rest(kb):
    question = "How long are invoices kept?"
    [passage] = [p for p in kb.passages.values() if p.metadata["section"] == "Data retention"]
    [compressed], share = compress([question], [passage])
    assert compressed.page_content == "Invoices are kept for seven years to satisfy tax law."
    assert share < 0.4


def test_compression_serves_every_part_of_a_question(kb):
    passages = [
        p for p in kb.passages.values() if p.metadata["section"] in {"Annual leave", "Learning budget"}
    ]
    compressed, _ = compress(
        ["How many vacation days do I get, and how much is the learning budget?"], passages
    )
    text = " ".join(p.page_content for p in compressed)
    assert "24 days" in text
    assert "1,200 dollars" in text


def test_reranking_never_loses_the_clause_that_was_cited(kb):
    question = "What does clause 4.3 say?"
    assert rerank([question], list(kb.passages.values()), 1)[0].metadata["section"] == "4.3 Service levels"


# --- 3. Modular -----------------------------------------------------------------------------------


def test_modular_runs_different_modules_and_merges_them():
    run = answer_question(
        "modular", "How many late deliveries were there per supplier in 2025, and what does clause 9.1 say?"
    )
    used = {entry["summary"].split(" for ")[0] for entry in run.trace if entry["step"] == "run_module"}
    assert {"SQL query", "Keyword search", "Vector search"} <= used
    assert {c["retriever"] for c in run.citations} >= {"sql"}
    assert "twelve months" in run.answer


def test_modular_uses_only_the_modules_it_is_given():
    options = Options(modules=("vector",))
    run = answer_question(
        "modular", "How many late deliveries were there per supplier in 2025?", options=options
    )
    used = {entry["summary"].split(" for ")[0] for entry in run.trace if entry["step"] == "run_module"}
    assert used == {"Vector search"}


@pytest.mark.parametrize("sql", ["DROP TABLE supplier", "SELECT no_such_column FROM supplier"])
def test_modular_answers_from_other_modules_when_the_sql_fails(sql):
    class BadSql(LocalReasoner):
        def write_sql(self, question, catalog):
            return sql

    run = answer_question(
        "modular",
        "How many late deliveries were there per supplier in 2025, and what does clause 9.1 say?",
        reasoner=BadSql(),
    )
    assert any("failed" in entry["summary"] for entry in run.trace if entry["step"] == "run_module")
    assert "twelve months" in run.answer


# --- 4. Agentic -----------------------------------------------------------------------------------


def test_agent_picks_sources_and_builds_on_what_it_found():
    run = answer_question(
        "agentic",
        "Which supplier had the most late deliveries in 2025, and what penalty does its contract set?",
    )
    searches = [entry["summary"] for entry in run.trace if entry["step"] == "search"]
    assert searches[0].startswith("SQL query found")
    assert "(Nordwind Components)" in [e["summary"] for e in run.trace if e["step"] == "decide"][1]


def test_agent_stops_as_soon_as_the_evidence_is_sufficient():
    run = answer_question("agentic", "How long is parental leave?")
    assert steps(run) == ["decide", "search", "decide", "generate"]


def test_agent_searches_for_every_part_separately():
    """Evidence for the ceramic coating also looks relevant to the polymer coating, but is not the answer."""
    run = answer_question("agentic", "Compare the limitations of the ceramic and polymer coatings.")
    assert steps(run).count("search") == 2
    assert "300 degrees" in run.answer
    assert "140 degrees" in run.answer


def test_agent_tries_other_sources_and_then_admits_defeat():
    run = answer_question("agentic", "Which vaccine is required for travel to Peru?")
    assert steps(run).count("search") == 2
    assert not run.answered


class Scripted(LocalReasoner):
    """Replays fixed agent steps, then finishes."""

    def __init__(self, *moves):
        self.moves = list(moves)

    def next_step(self, question, evidence, history, entities):
        return self.moves.pop(0) if self.moves else AgentStep(action="finish", reason="Done.")


def test_agent_cannot_search_forever():
    endless = [
        AgentStep(action="search", source="vector", query=f"query {n}", reason="More.") for n in range(50)
    ]
    run = answer_question(
        "agentic", "How long is parental leave?", reasoner=Scripted(*endless), options=Options(max_steps=3)
    )
    assert steps(run).count("search") == 3
    assert "Stopped after 3 searches" in [e["summary"] for e in run.trace if e["step"] == "decide"][-1]


def test_agent_does_not_repeat_a_search():
    same = AgentStep(action="search", source="vector", query="parental leave", reason="Again.")
    run = answer_question("agentic", "How long is parental leave?", reasoner=Scripted(same, same, same))
    assert steps(run).count("search") == 1


def test_agent_survives_dangerous_sql():
    class Dangerous(Scripted):
        def write_sql(self, question, catalog):
            return "DROP TABLE supplier"

    agent = Dangerous(
        AgentStep(action="search", source="sql", query="late deliveries", reason="Try SQL."),
        AgentStep(action="search", source="vector", query="parental leave", reason="Try text."),
    )
    run = answer_question("agentic", "How long is parental leave?", reasoner=agent)
    assert "failed" in summary_of(run, "search")
    assert "18 weeks" in run.answer


# --- 5. Graph -------------------------------------------------------------------------------------


def test_graph_answers_what_no_single_passage_states():
    run = answer_question("graph", "Which products are affected if Kestrel Mining stops deliveries?")
    assert steps(run) == ["link_entities", "traverse", "add_sources", "generate"]
    assert "HX-350" in run.answer
    assert run.citations[0]["path"][0] == "Kestrel Mining"


def test_graph_falls_back_to_text_without_a_known_entity():
    run = answer_question("graph", "How long is parental leave?")
    assert "search_text" in steps(run)
    assert "18 weeks" in run.answer


# --- 6. Corrective --------------------------------------------------------------------------------


def test_corrective_leaves_good_evidence_alone():
    run = answer_question("corrective", "How long is the warranty of the HX-200?")
    assert steps(run) == ["retrieve", "grade", "refine", "generate"]


def test_corrective_repairs_poor_retrieval():
    """Embeddings blur clause numbers, so the first search misses. The corrective search does not."""
    run = answer_question("corrective", "What does clause 11.2 say?")
    assert steps(run) == ["retrieve", "grade", "correct", "grade", "refine", "generate"]
    assert "five years" in run.answer


def test_corrective_declines_when_nothing_holds_up():
    run = answer_question("corrective", "What is the warranty on the HX-900 pump?")
    assert (run.answered, run.answer, run.citations) == (False, NOT_FOUND, [])


@pytest.fixture
def tavily(settings, monkeypatch):
    """Web search is configured; the test decides what it returns."""
    settings.RAG = settings.RAG | {"TAVILY_API_KEY": "key"}
    sent = []

    def install(response):
        def post(url, **kwargs):
            sent.append((url, kwargs))
            if isinstance(response, Exception):
                raise response
            return httpx.Response(200, json=response, request=httpx.Request("POST", url))

        monkeypatch.setattr(web.httpx, "post", post)
        return sent

    return install


def test_corrective_can_use_the_web(tavily):
    result = {
        "title": "Pump news",
        "url": "https://example.com/hx-900",
        "content": "The HX-900 pump has a warranty of 60 months.",
    }
    sent = tavily({"results": [result]})
    run = answer_question("corrective", "What is the warranty on the HX-900 pump?")
    assert "60 months" in run.answer
    assert run.citations[0]["source"] == "https://example.com/hx-900"
    assert sent[0][1]["headers"] == {"Authorization": "Bearer key"}


@pytest.mark.parametrize(
    "response",
    [httpx.ConnectError("offline"), {"error": "quota"}, {"results": [{"content": "No title or address."}]}],
    ids=["offline", "refused", "malformed"],
)
def test_corrective_works_without_the_web(tavily, response):
    tavily(response)
    assert not answer_question("corrective", "What is the warranty on the HX-900 pump?").answered


def test_questions_stay_private_unless_web_search_is_configured(monkeypatch):
    monkeypatch.setattr(web.httpx, "post", lambda *a, **k: pytest.fail("sent a question to the web"))
    answer_question("corrective", "What is the warranty on the HX-900 pump?")


# --- 7. Self-RAG ----------------------------------------------------------------------------------


class Hallucinating(LocalReasoner):
    """Invents a figure in the first ``lies`` drafts."""

    def __init__(self, lies):
        self.lies = lies
        self.feedback = []

    def answer(self, question, documents, feedback=""):
        self.feedback.append(feedback)
        if len(self.feedback) <= self.lies:
            return Draft(answered=True, text="The HX-200 has a warranty of 99 months. [1]")
        return super().answer(question, documents)


def test_self_rag_rejects_an_invented_figure_and_writes_again():
    reasoner = Hallucinating(lies=1)
    run = answer_question("self", "How long is the warranty of the HX-200?", reasoner=reasoner)
    assert steps(run).count("generate") == 2
    assert "24 months" in run.answer
    assert "99" not in run.answer
    assert "99" in reasoner.feedback[1]


def test_self_rag_declines_rather_than_return_an_unsupported_answer():
    run = answer_question("self", "How long is the warranty of the HX-200?", reasoner=Hallucinating(lies=10))
    assert (run.answered, run.answer) == (False, NOT_FOUND)
    assert steps(run)[-1] == "decline"


def test_self_rag_skips_retrieval_when_it_is_not_needed():
    run = answer_question("self", "What is 12 * 12?")
    assert steps(run) == ["assess_need", "answer_directly"]
    assert "144" in run.answer


def test_self_rag_drops_irrelevant_passages():
    run = answer_question("self", "How many characters must a password have?")
    kept, total = summary_of(run, "filter_relevant").split()[0], summary_of(run, "filter_relevant").split()[2]
    assert 0 < int(kept) < int(total)


# --- 8. Adaptive ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "route", "inner_step"),
    [
        ("Hello there", "direct", None),
        ("How long is parental leave?", "vector", "retrieve"),
        ("What does section 14.2 say?", "keyword", "keyword"),
        ("Compare the warranty in the Nordwind and Castellan agreements.", "agentic", "decide"),
        ("Who does Priya Raman report to?", "graph", "traverse"),
        ("How many late deliveries did Castellan Drives have in 2024?", "agentic", "search"),
    ],
)
def test_adaptive_picks_a_strategy_and_shows_its_steps(question, route, inner_step):
    run = answer_question("adaptive", question)
    assert run.route == route
    assert run.answered
    assert steps(run)[0] == "classify"
    if inner_step:
        assert inner_step in steps(run)


# --- 9. Multimodal --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "modality", "location"),
    [
        ("What does the chart say about energy use of the HX-500?", "chart", None),
        ("Which torque does the table give for the motor bracket?", "table", "page"),
        ("What comes after the booster pump in the cooling loop diagram?", "diagram", "page"),
        ("Who received the goods on the scanned delivery note?", "image", "page"),
        ("How high was the order intake on the earnings call?", "audio", "start"),
        ("How long should I wait according to the training video?", "video", "start"),
    ],
)
def test_multimodal_searches_the_format_the_question_names(question, modality, location):
    run = answer_question("multimodal", question)
    assert run.answered
    assert {c["modality"] for c in run.citations} == {modality}
    if location:
        assert location in run.citations[0]


def test_multimodal_searches_everything_when_no_format_is_named():
    run = answer_question("multimodal", "How long is parental leave?")
    assert steps(run).count("search_modality") == 7
    assert "18 weeks" in run.answer


def test_multimodal_looks_elsewhere_when_the_named_format_has_nothing():
    run = answer_question("multimodal", "Does the chart say how long parental leave is?")
    assert "widen" in steps(run)
    assert "18 weeks" in run.answer


def test_every_decision_can_be_overridden():
    """The graphs depend on the Reasoner interface only, so any implementation can drive them."""

    class NeverRetrieve(LocalReasoner):
        def needs_retrieval(self, question):
            return Decision(value=False, reason="Forced.")

    run = answer_question("self", "How long is parental leave?", reasoner=NeverRetrieve())
    assert steps(run) == ["assess_need", "answer_directly"]
