"""The HTTP API. Served by `manage.py runbolt`, documented at /docs."""

from contextlib import asynccontextmanager

from django_bolt import BoltAPI
from django_bolt.concurrency import sync_to_thread
from django_bolt.openapi import OpenAPIConfig
from django_bolt.openapi.spec import Tag

from apps.core.api import router as system_router
from apps.core.middleware import DomainErrorMiddleware
from apps.knowledge.api import router as knowledge_router
from apps.rag.api import router as rag_router
from apps.reasoning import encoders


@asynccontextmanager
async def load_models(app: BoltAPI):
    """Load the ONNX models at startup, so that the first question is as fast as the rest."""
    await sync_to_thread(encoders.embeddings)
    await sync_to_thread(encoders.relevance_model)
    yield


api = BoltAPI(
    lifespan=load_models,
    middleware=[DomainErrorMiddleware],
    openapi_config=OpenAPIConfig(
        title="Multiple RAG Architectures",
        version="1.0.0",
        description="Nine retrieval-augmented generation architectures behind one API. "
        "Every answer comes with citations and a trace of the steps that led to it.",
        tags=[
            Tag(name="RAG", description="Ask questions, follow a run live and compare architectures"),
            Tag(name="Knowledge base", description="Manage collections and documents, explore the graph"),
            Tag(name="System", description="Health of the service"),
        ],
    ),
)
# The prefix sits on the routers. On the BoltAPI itself it would also move the Django admin.
for router in (rag_router, knowledge_router, system_router):
    api.include_router(router, prefix="/api")
