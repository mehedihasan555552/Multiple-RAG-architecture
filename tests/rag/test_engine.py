import pytest
from langchain_core.documents import Document

from apps.core.errors import NotFoundError
from apps.rag.engine import answer_question, cite, stream_answer
from apps.rag.models import QueryRun

DOCUMENTS = [Document(f"Text {n}.", metadata={"title": f"Doc {n}"}) for n in (1, 2, 3)]


def test_citations_are_numbered_in_order_of_appearance():
    text, citations = cite("B. [3] A. [1] B again. [3]", DOCUMENTS)
    assert text == "B. [1] A. [2] B again. [1]"
    assert [(c["number"], c["title"]) for c in citations] == [(1, "Doc 3"), (2, "Doc 1")]


def test_citations_of_documents_that_do_not_exist_are_removed():
    text, citations = cite("Real [2], invented [9] and zero [0].", DOCUMENTS)
    assert text == "Real [1], invented and zero."
    assert len(citations) == 1


@pytest.mark.django_db
def test_steps_are_streamed_before_the_result():
    *steps, run = stream_answer("adaptive", "Who does Priya Raman report to?")
    assert [s["step"] for s in steps] == [s["step"] for s in run.trace]
    assert all(s["duration_ms"] >= 0 for s in steps)
    assert isinstance(run, QueryRun)


@pytest.mark.django_db
def test_every_run_is_recorded():
    run = answer_question("naive", "How long is parental leave?")
    stored = QueryRun.objects.get(pk=run.pk)
    assert stored.reasoner == "local"
    assert "18 weeks" in stored.answer
    assert stored.citations[0]["section"] == "Parental leave"


@pytest.mark.django_db
def test_unknown_names_are_reported():
    with pytest.raises(NotFoundError, match="naive, advanced"):
        answer_question("fancy", "Hello")
    with pytest.raises(NotFoundError, match="no collection"):
        answer_question("naive", "Hello", collection="missing")
