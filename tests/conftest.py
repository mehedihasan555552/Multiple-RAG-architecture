import pytest
from django_bolt.testing import TestClient

from apps.knowledge.base import load_knowledge_base
from apps.knowledge.models import Collection
from apps.reasoning import get_reasoner


@pytest.fixture(scope="session")
def django_db_setup(django_db_setup, django_db_blocker):
    """Load the sample data once, with the real models: embeddings, reranker, OCR and speech recognition.

    It is committed, not wrapped in a transaction, so that every test can read it from any thread.
    """
    from apps.knowledge import demo

    with django_db_blocker.unblock():
        demo.load_documents()
        demo.load_analytics()


@pytest.fixture
def kb(db):
    return load_knowledge_base("demo")


@pytest.fixture
def reasoner():
    return get_reasoner()


@pytest.fixture
def collection(db):
    return Collection.objects.create(slug="scratch", name="Scratch")


@pytest.fixture
def client(db):
    from config.api import api

    with TestClient(api) as client:
        yield client
