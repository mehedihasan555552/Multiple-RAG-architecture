"""Adding and removing documents. The database is the source of truth; the vector index follows it."""

import hashlib
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

from django.conf import settings
from django.core.files import File
from django.core.files.storage import default_storage
from django.db import transaction
from django.db.models import QuerySet
from langchain_core.documents import Document as Passage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from apps.core.errors import NotFoundError, UnreadableDocumentError
from apps.reasoning import get_reasoner
from apps.reasoning.base import Reasoner, Triple

from .base import as_passage
from .indexes import VectorIndex, entity_key
from .loaders import load_file
from .loaders.text import read_text
from .models import Chunk, Collection, Document, Entity, Relation

_LOCATION_KEYS = ("page", "start", "end", "asset")


def split_passages(passages: Sequence[Passage]) -> list[Passage]:
    """Cut long passages at paragraph, line and sentence ends, with some overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.RAG["CHUNK_SIZE"],
        chunk_overlap=settings.RAG["CHUNK_OVERLAP"],
        separators=[r"\n\n", r"\n", r"(?<=[.!?])\s+", r"\s+", ""],
        is_separator_regex=True,
    )
    return splitter.split_documents(passages)


def title_from(path: Path, source: str) -> str:
    """The first Markdown heading, or else the original file name made readable."""
    if path.suffix.lower() == ".md" and (match := re.match(r"\s*#\s+(.+)", read_text(path))):
        return match[1].strip()
    words = re.sub(r"[_-]+", " ", Path(source).stem).strip()
    return words[:1].upper() + words[1:]


def ingest_file(
    collection: Collection,
    path: Path,
    *,
    source: str = "",
    title: str = "",
    metadata: Mapping | None = None,
    reasoner: Reasoner | None = None,
) -> tuple[Document, bool]:
    """Read, split, index and store a file. Returns the document and whether it is new.

    The same content is stored once per collection, so running an import twice is harmless.
    """
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if existing := collection.documents.filter(checksum=checksum).first():
        return existing, False

    # Reading, recognising and asking a model can take a while, so it happens before the transaction.
    reasoner = reasoner or get_reasoner()
    source = source or path.name
    title = (title or title_from(path, source))[:200]
    passages = split_passages(load_file(path, title, reasoner))
    if not passages:
        raise UnreadableDocumentError("No readable content was found in the file.")
    triples = [reasoner.extract_triples(p.page_content) for p in passages]

    with transaction.atomic():
        collection = _lock(collection)
        document = Document(
            collection=collection,
            title=title,
            source=source[:255],
            metadata=dict(metadata or {}),
            checksum=checksum,
        )
        with path.open("rb") as file:
            document.file.save(f"{checksum[:16]}{path.suffix.lower()}", File(file), save=True)
        chunks = Chunk.objects.bulk_create(
            Chunk(
                document=document,
                position=position,
                text=passage.page_content,
                section=passage.metadata.get("section", "")[:255],
                modality=passage.metadata["modality"],
                location={k: passage.metadata[k] for k in _LOCATION_KEYS if k in passage.metadata},
            )
            for position, passage in enumerate(passages)
        )
        for chunk, found in zip(chunks, triples, strict=True):
            _store_triples(collection, chunk, found)
        collection.touch()
        # Last, so that a failure here rolls the rows back. Vectors left behind by a failed commit
        # are harmless: search results without a matching row are ignored.
        VectorIndex(collection.uid.hex).add([as_passage(chunk) for chunk in chunks])
    return document, True


def _store_triples(collection: Collection, chunk: Chunk, triples: Sequence[Triple]) -> None:
    for triple in triples:
        ends = []
        for name, kind in ((triple.subject, triple.subject_kind), (triple.object, triple.object_kind)):
            entity, _ = Entity.objects.get_or_create(
                collection=collection, key=entity_key(name), defaults={"name": name, "kind": kind.lower()}
            )
            ends.append(entity)
        if ends[0] != ends[1]:
            Relation.objects.get_or_create(
                source=ends[0],
                target=ends[1],
                kind=triple.relation,
                chunk=chunk,
                defaults={"detail": triple.detail},
            )


def delete_document(document: Document) -> None:
    chunk_ids = list(document.chunks.values_list("pk", flat=True))
    with transaction.atomic():
        collection = _lock(document.collection)
        _delete_files_after_commit(collection.documents.filter(pk=document.pk))
        document.delete()
        Entity.objects.filter(collection=collection, outgoing=None, incoming=None).delete()
        collection.touch()
        VectorIndex(collection.uid.hex).remove(chunk_ids)


def delete_collection(collection: Collection) -> None:
    """Remove a collection with its documents, vectors and graph."""
    with transaction.atomic():
        collection = _lock(collection)
        _delete_files_after_commit(collection.documents.all())
        indexes = [uid.hex for uid in (collection.uid, collection.retired_uid) if uid]
        collection.delete()
        transaction.on_commit(lambda: [VectorIndex(uid).drop() for uid in indexes])


def _delete_files_after_commit(documents: QuerySet[Document]) -> None:
    """The uploaded files and the pictures taken from them. Call this before deleting the rows."""
    locations = Chunk.objects.filter(document__in=documents).values_list("location", flat=True)
    assets = [location["asset"] for location in locations if "asset" in location]
    names = [name for name in (*documents.values_list("file", flat=True), *assets) if name]
    transaction.on_commit(lambda: [default_storage.delete(name) for name in names])


def rebuild_vector_index(collection: Collection) -> int:
    """Recreate the vector index from the database, for example after changing the embedding model.

    The new index is built next to the old one and then takes its place, so questions can be answered
    all the time.
    """
    with transaction.atomic():
        collection = _lock(collection)
        if collection.retired_uid:
            VectorIndex(collection.retired_uid.hex).drop()
        chunks = Chunk.objects.filter(document__collection=collection).select_related("document")
        passages = [as_passage(chunk) for chunk in chunks]
        collection.retired_uid, collection.uid = collection.uid, uuid.uuid4()
        index = VectorIndex(collection.uid.hex)
        if passages:
            index.add(passages)
        collection.save(update_fields=["uid", "retired_uid"])
        collection.touch()
    return len(passages)


def _lock(collection: Collection) -> Collection:
    """Read the collection again and let nobody else change it until the transaction ends.

    Otherwise a document could be added to an index that a rebuild has just replaced.
    """
    try:
        return Collection.objects.select_for_update().get(pk=collection.pk)
    except Collection.DoesNotExist as exc:
        raise NotFoundError(f'The collection "{collection.slug}" has been deleted.') from exc
