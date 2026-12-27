import subprocess
import sys

import pytest
from django.conf import settings
from django.core.files.storage import default_storage

from apps.core.errors import NotFoundError
from apps.knowledge import services
from apps.knowledge.base import find_abbreviations, load_knowledge_base
from apps.knowledge.indexes import VectorIndex, chroma_client
from apps.knowledge.models import Chunk, Document, Entity, Relation
from apps.knowledge.services import (
    delete_collection,
    delete_document,
    ingest_file,
    rebuild_vector_index,
    split_passages,
)

pytestmark = pytest.mark.django_db

TEXT = "# Harbour Rules\n\n## Docks\nTern Logistics operates the Crane Seven. Ships may stay for 36 hours.\n"


@pytest.fixture
def document(collection, tmp_path):
    file = tmp_path / "harbour_rules.md"
    file.write_text(TEXT)
    document, created = ingest_file(collection, file, metadata={"domain": "operations"})
    assert created
    return document


def search(query="How long may ships stay?"):
    return [p.page_content for p in load_knowledge_base("scratch").vector_search(query, 3)]


def test_long_text_is_split_into_overlapping_chunks_at_sentence_ends():
    from langchain_core.documents import Document as Passage

    sentences = [f"Sentence number {n} talks about a topic of its own." for n in range(60)]
    chunks = split_passages([Passage(" ".join(sentences), metadata={"section": "A"})])
    size = settings.RAG["CHUNK_SIZE"]
    assert len(chunks) > 3
    assert all(len(c.page_content) <= size for c in chunks)
    assert all(c.page_content.startswith("Sentence") and c.page_content.endswith(".") for c in chunks)
    assert chunks[0].page_content.split(". ")[-1].rstrip(".") in chunks[1].page_content
    assert {c.metadata["section"] for c in chunks} == {"A"}


def test_chunks_are_embedded_and_stored_in_the_vector_database(kb):
    stored = kb.vector._store.get(include=["embeddings"])
    assert {int(i) for i in stored["ids"]} == set(kb.passages)
    assert all(len(vector) == 384 for vector in stored["embeddings"])


def test_ingested_text_is_searchable_with_its_metadata(document):
    assert document.title == "Harbour Rules"
    kb = load_knowledge_base("scratch")
    [passage] = kb.vector_search("How long may ships stay?", 1)
    assert "36 hours" in passage.page_content
    assert passage.metadata["section"] == "Docks"
    assert passage.metadata["domain"] == "operations"
    assert kb.graph.names == ["Crane Seven", "Tern Logistics"]


def test_same_content_is_stored_once(collection, document, tmp_path):
    copy = tmp_path / "copy.md"
    copy.write_text(TEXT)
    again, created = ingest_file(collection, copy)
    assert (again, created) == (document, False)
    assert collection.documents.count() == 1


def test_nothing_is_kept_when_indexing_fails(collection, tmp_path, monkeypatch):
    def fail(self, documents):
        raise ConnectionError("vector database is down")

    monkeypatch.setattr(VectorIndex, "add", fail)
    file = tmp_path / "rules.md"
    file.write_text(TEXT)
    with pytest.raises(ConnectionError):
        ingest_file(collection, file)
    assert not Document.objects.filter(collection=collection).exists()
    assert not Entity.objects.filter(collection=collection).exists()


def test_deleting_removes_rows_vectors_entities_and_files(document, django_capture_on_commit_callbacks):
    assert search()
    stored = document.file.name
    assert default_storage.exists(stored)
    with django_capture_on_commit_callbacks(execute=True):
        delete_document(document)
    assert search() == []
    assert not default_storage.exists(stored)
    assert not Chunk.objects.filter(document__collection__slug="scratch").exists()
    assert not Entity.objects.filter(collection__slug="scratch").exists()
    assert not Relation.objects.filter(source__collection__slug="scratch").exists()


def test_deleting_a_collection_removes_everything_in_it(
    collection, document, tmp_path, django_capture_on_commit_callbacks
):
    rebuild_vector_index(collection)  # so that there is a retired index as well
    running = load_knowledge_base("scratch")
    others = Chunk.objects.exclude(document__collection=collection).count()
    indexes = {index.name for index in chroma_client().list_collections()}
    with django_capture_on_commit_callbacks(execute=True):
        delete_collection(collection)

    assert not default_storage.exists(document.file.name)
    assert not Entity.objects.filter(name="Tern Logistics").exists()
    assert Chunk.objects.count() == others > 0
    assert len(indexes - {index.name for index in chroma_client().list_collections()}) == 2
    # A question, an upload and a second deletion that began earlier fail with a clear message.
    (tmp_path / "late.md").write_text("# Tides\n\nHigh tide is at noon.\n")
    for action in (
        search,
        lambda: running.vector_search("How long may ships stay?", 1),
        lambda: ingest_file(collection, tmp_path / "late.md"),
        lambda: delete_collection(collection),
    ):
        with pytest.raises(NotFoundError):
            action()


def test_vector_index_can_be_rebuilt_while_questions_are_answered(collection, document, tmp_path):
    running = load_knowledge_base("scratch")  # what a run that started earlier holds on to
    assert rebuild_vector_index(collection) == 1
    assert "36 hours" in running.vector_search("How long may ships stay?", 1)[0].page_content
    assert load_knowledge_base("scratch") is not running
    assert "36 hours" in search()[0]
    # The caller's object still names the old index. New documents must go to the current one.
    (tmp_path / "more.md").write_text("# Tides\n\nHigh tide is at noon.\n")
    ingest_file(collection, tmp_path / "more.md")
    assert "noon" in search("When is high tide?")[0]
    assert rebuild_vector_index(collection) == 2


def test_knowledge_base_is_reused_until_the_collection_changes(collection, document, tmp_path):
    first = load_knowledge_base("scratch")
    assert load_knowledge_base("scratch") is first
    (tmp_path / "more.md").write_text("# Tides\n\nHigh tide is at noon.\n")
    ingest_file(collection, tmp_path / "more.md")
    assert load_knowledge_base("scratch") is not first


def test_vectors_written_by_another_process_become_visible(collection, document):
    """An embedded Chroma index keeps state in memory. Reopening it is what makes several processes work."""
    before = VectorIndex(collection.uid.hex)
    assert len(before.search("harbour", 10)) == 1
    script = f"""
import chromadb
client = chromadb.PersistentClient(path={str(settings.RAG["CHROMA_PATH"])!r}, settings=chromadb.Settings(anonymized_telemetry=False))
client.get_collection("kb-{collection.uid.hex}").add(ids=["999999"], embeddings=[[0.1] * 384], documents=["from elsewhere"])
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    assert len(before.search("harbour", 10)) == 1
    assert len(VectorIndex(collection.uid.hex, reopen=True).search("harbour", 10)) == 2


def test_abbreviations_are_collected_from_the_documents(kb):
    assert kb.glossary["EDD"] == "Enhanced Due Diligence"
    assert kb.glossary["KYC"] == "Know Your Customer"
    assert find_abbreviations(["the Data Protection Officer (DPO) replies (ASAP)"]) == {
        "DPO": "Data Protection Officer"
    }


def test_titles_come_from_the_heading_or_the_file_name(tmp_path):
    file = tmp_path / "upload.md"
    file.write_text("# Real Title\n")
    assert services.title_from(file, "upload.md") == "Real Title"
    file.write_text("no heading")
    assert services.title_from(file, "late_delivery-notes.md") == "Late delivery notes"
