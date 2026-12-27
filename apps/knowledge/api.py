"""Collections, documents and the knowledge graph."""

import tempfile
from pathlib import Path
from typing import Annotated

import msgspec
from django.conf import settings
from django.db.models import Count
from django_bolt import Router, UploadFile
from django_bolt.concurrency import sync_to_thread
from django_bolt.exceptions import Conflict, UnprocessableEntity
from django_bolt.middleware import rate_limit
from django_bolt.params import File, Form, Query

from apps.core.errors import NotFoundError
from apps.core.security import route_protection

from .base import load_knowledge_base
from .models import Collection, Document
from .services import delete_collection, delete_document, ingest_file

router = Router(tags=["Knowledge base"], **route_protection())

Metadata = dict[str, str | int | float]


class CollectionIn(msgspec.Struct):
    slug: Annotated[str, msgspec.Meta(pattern=r"^[a-z0-9][a-z0-9-]{0,48}$", examples=["contracts"])]
    name: Annotated[str, msgspec.Meta(min_length=1, max_length=120)]
    description: str = ""


class CollectionOut(msgspec.Struct):
    slug: str
    name: str
    description: str
    documents: int


class DocumentOut(msgspec.Struct):
    id: int
    title: str
    source: str
    metadata: Metadata
    passages: int


class GraphNode(msgspec.Struct):
    name: str
    kind: str


class GraphEdge(msgspec.Struct):
    source: str
    target: str
    kind: str
    detail: str


class Neighbourhood(msgspec.Struct):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


@router.get("/collections")
async def list_collections() -> list[CollectionOut]:
    """List all collections with the number of documents in each."""
    rows = Collection.objects.annotate(total=Count("documents"))
    return [CollectionOut(c.slug, c.name, c.description, c.total) async for c in rows]


@router.post("/collections", status_code=201)
async def create_collection(data: CollectionIn) -> CollectionOut:
    """Create an empty collection."""
    details = {"name": data.name, "description": data.description}
    _, created = await Collection.objects.aget_or_create(slug=data.slug, defaults=details)
    if not created:
        raise Conflict(f'A collection named "{data.slug}" already exists.')
    return CollectionOut(data.slug, data.name, data.description, 0)


@router.delete("/collections/{slug}", status_code=204)
async def remove_collection(slug: str) -> None:
    """Delete a collection with all its documents."""
    await sync_to_thread(delete_collection, await _collection(slug))


@router.get("/collections/{slug}/documents")
async def list_documents(slug: str) -> list[DocumentOut]:
    """List the documents of a collection."""
    collection = await _collection(slug)
    return [_document_out(d) async for d in collection.documents.annotate(total=Count("chunks"))]


@router.post("/collections/{slug}/documents", status_code=201)
@rate_limit(rps=5, burst=20)
async def upload_document(
    slug: str,
    file: Annotated[UploadFile, File(max_size=settings.MAX_UPLOAD_BYTES)],
    title: Annotated[str, Form()] = "",
    metadata: Annotated[str, Form()] = "{}",
) -> DocumentOut:
    """Add a document: Markdown, text, CSV, PDF, image, audio or video.

    `metadata` is a JSON object with attributes to filter by, for example `{"domain": "legal", "year": 2025}`.
    Uploading the same content again returns the existing document.
    """
    try:
        attributes = msgspec.json.decode(metadata, type=Metadata)
    except msgspec.DecodeError as exc:
        raise UnprocessableEntity(
            f"metadata must be a JSON object with text and number values: {exc}"
        ) from exc
    collection = await _collection(slug)
    content, name = await file.read(), Path(file.filename or "upload").name
    return await sync_to_thread(_ingest, collection, content, name, title, attributes)


@router.delete("/documents/{document_id}", status_code=204)
async def remove_document(document_id: int) -> None:
    """Delete a document with its passages, vectors and graph relationships."""
    document = await Document.objects.select_related("collection").filter(pk=document_id).afirst()
    if document is None:
        raise NotFoundError(f"There is no document with the id {document_id}.")
    await sync_to_thread(delete_document, document)


@router.get("/collections/{slug}/graph")
async def explore_graph(
    slug: str,
    entity: Annotated[str, Query(description="Name of an entity, for example Nordwind Components")],
    hops: Annotated[int, Query(ge=1, le=4)] = 1,
) -> Neighbourhood:
    """Show what surrounds an entity in the knowledge graph."""
    kb = await sync_to_thread(load_knowledge_base, slug)
    nodes, edges = kb.graph.neighbourhood(entity, hops)
    if not nodes:
        raise NotFoundError(f'There is no entity named "{entity}" in this collection.')
    return Neighbourhood([GraphNode(**n) for n in nodes], [GraphEdge(**e) for e in edges])


async def _collection(slug: str) -> Collection:
    collection = await Collection.objects.filter(slug=slug).afirst()
    if collection is None:
        raise NotFoundError(f'There is no collection named "{slug}".')
    return collection


def _ingest(collection: Collection, content: bytes, name: str, title: str, metadata: Metadata) -> DocumentOut:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{Path(name).suffix.lower()}"
        path.write_bytes(content)
        document, _ = ingest_file(collection, path, source=name, title=title, metadata=metadata)
    document.total = document.chunks.count()
    return _document_out(document)


def _document_out(document: Document) -> DocumentOut:
    return DocumentOut(document.pk, document.title, document.source, document.metadata, document.total)
