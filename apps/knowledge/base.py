"""``KnowledgeBase``: everything a RAG run may read, loaded once and never changed.

LangGraph runs nodes on worker threads, where the Django ORM would open extra connections that
nobody closes. Graphs therefore receive this read-only object instead of touching the database.
It also means one answer never mixes two versions of a collection.
"""

import re
import threading
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field

from langchain_core.documents import Document as Passage

from apps.core.errors import NotFoundError

from .indexes import Filters, KeywordIndex, KnowledgeGraph, VectorIndex
from .models import Chunk, Collection, Entity, Relation

# Attributes that filters may use. They come from Document.metadata, plus the passage modality.
FACETS = ("domain", "doc_type", "year", "status", "modality")

_ABBREVIATION = re.compile(r"((?:[A-Z][\w-]*[ -](?:of |and |the |your )?){1,6})\(([A-Z]{2,6})s?\)")


@dataclass(frozen=True)
class KnowledgeBase:
    slug: str
    revision: str
    passages: Mapping[int, Passage]
    vector: VectorIndex
    keyword: KeywordIndex
    graph: KnowledgeGraph
    facets: Mapping[str, set]
    glossary: Mapping[str, str] = field(default_factory=dict)

    def vector_search(self, query: str, k: int, filters: Filters | None = None) -> list[Passage]:
        return self._passages(self.vector.search(query, k, filters), "vector")

    def keyword_search(self, query: str, k: int, filters: Filters | None = None) -> list[Passage]:
        return self._passages(self.keyword.search(query, k, filters), "keyword")

    def _passages(self, hits: list[tuple[int, float]], retriever: str) -> list[Passage]:
        # A chunk missing from this snapshot was removed or added after it was loaded: skip it.
        return [
            passage.model_copy(
                update={"metadata": passage.metadata | {"score": round(score, 4), "retriever": retriever}}
            )
            for chunk_id, score in hits
            if (passage := self.passages.get(chunk_id))
        ]


def as_passage(chunk: Chunk) -> Passage:
    document = chunk.document
    attributes = {
        key: value for key, value in document.metadata.items() if isinstance(value, str | int | float)
    }
    return Passage(
        chunk.text,
        metadata={
            **attributes,
            **chunk.location,
            "chunk_id": chunk.pk,
            "document_id": document.pk,
            "title": document.title,
            "source": document.source,
            "section": chunk.section,
            "modality": chunk.modality,
        },
    )


def find_abbreviations(texts) -> dict[str, str]:
    """Definitions such as "Know Your Customer (KYC)", collected from the documents themselves."""
    glossary = {}
    for text in texts:
        for phrase, short in _ABBREVIATION.findall(text):
            words = [w for w in re.split(r"[ -]", phrase.strip()) if w]
            initials = "".join(w[0] for w in words).upper()
            position = initials.rfind(short)
            if position >= 0:
                glossary[short] = " ".join(words[position : position + len(short)])
    return glossary


_loaded: dict[str, KnowledgeBase] = {}
_load_lock = threading.Lock()


def load_knowledge_base(slug: str) -> KnowledgeBase:
    """The current state of a collection, rebuilt only when its revision has changed."""
    collection = Collection.objects.filter(slug=slug).first()
    if collection is None:
        _loaded.pop(slug, None)
        raise NotFoundError(f'There is no collection named "{slug}".')
    revision = str(collection.revision)
    current = _loaded.get(slug)
    if current and current.revision == revision:
        return current
    with _load_lock:
        current = _loaded.get(slug)
        if not current or current.revision != revision:
            current = _loaded[slug] = _build(collection, revision)
    return current


def _build(collection: Collection, revision: str) -> KnowledgeBase:
    chunks = Chunk.objects.filter(document__collection=collection).select_related("document")
    passages = {chunk.pk: as_passage(chunk) for chunk in chunks}
    facets = defaultdict(set)
    for passage in passages.values():
        for key in FACETS:
            if passage.metadata.get(key) not in (None, ""):
                facets[key].add(passage.metadata[key])
    entities = Entity.objects.filter(collection=collection)
    relations = Relation.objects.filter(source__collection=collection)
    return KnowledgeBase(
        slug=collection.slug,
        revision=revision,
        passages=passages,
        vector=VectorIndex(collection.uid.hex, reopen=True),
        keyword=KeywordIndex(list(passages.values())),
        graph=KnowledgeGraph(
            entities.values_list("pk", "name", "kind"),
            relations.values_list("source_id", "target_id", "kind", "detail", "chunk_id"),
        ),
        facets=dict(facets),
        glossary=find_abbreviations(p.page_content for p in passages.values()),
    )
