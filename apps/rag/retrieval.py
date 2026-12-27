"""Retrieval building blocks that the architectures combine: sources, fusion, reranking and compression."""

from collections.abc import Callable, Sequence

from langchain_core.documents import Document

from apps.analytics.query import UnsafeQueryError, catalog, query_passages
from apps.core.text import in_context, split_sentences
from apps.knowledge.indexes import Filters, searchable_text
from apps.reasoning import encoders
from apps.reasoning.base import Source
from apps.reasoning.local import IRRELEVANT
from apps.reasoning.signals import asks_for_procedure, cited_by, decompose

from .state import RagContext, describe

_COMPRESSION_MARGIN = 8.0  # in cross-encoder logits
_CITED = 20.0  # above any logit: the clause that the question cites by number
_RRF_CONSTANT = 60  # the value from the original paper; it keeps one first place from dominating


# --- Sources --------------------------------------------------------------------------------------


def search_vector(ctx: RagContext, query: str, k: int, filters: Filters | None = None) -> list[Document]:
    return ctx.kb.vector_search(query, k, filters)


def search_keyword(ctx: RagContext, query: str, k: int, filters: Filters | None = None) -> list[Document]:
    return ctx.kb.keyword_search(query, k, filters)


def search_graph(ctx: RagContext, query: str, k: int, filters: Filters | None = None) -> list[Document]:
    return rerank([query], ctx.kb.graph.search(query, ctx.options.hops), k)


def search_sql(ctx: RagContext, query: str, k: int, filters: Filters | None = None) -> list[Document]:
    sql = ctx.reasoner.write_sql(query, catalog())
    return query_passages(sql) if sql else []


SOURCES: dict[Source, Callable[..., list[Document]]] = {
    "vector": search_vector,
    "keyword": search_keyword,
    "graph": search_graph,
    "sql": search_sql,
}
SOURCE_NAMES: dict[Source, str] = {
    "vector": "Vector search",
    "keyword": "Keyword search",
    "graph": "Graph search",
    "sql": "SQL query",
}


def look_up(ctx: RagContext, source: Source, query: str) -> tuple[list[Document], str]:
    """Search one source. Returns the passages and what came of it, in words.

    A language model can write SQL that is refused or fails. That must not end the run, because
    another source or another attempt may still have the answer.
    """
    try:
        found = SOURCES[source](ctx, query, ctx.options.top_k, ctx.options.filters)
    except UnsafeQueryError as exc:
        return [], f"failed. {exc}"
    return found, f"found {describe(found)}."


# --- Combining and trimming results ---------------------------------------------------------------


def identity(doc: Document) -> str:
    return str(doc.metadata.get("chunk_id") or doc.page_content)


def fuse(result_lists: Sequence[Sequence[Document]]) -> list[Document]:
    """Reciprocal rank fusion: merge rankings whose scores cannot be compared with each other."""
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = identity(doc)
            scores[key] = scores.get(key, 0) + 1 / (_RRF_CONSTANT + rank)
            documents.setdefault(key, doc)
    return [documents[key] for key in sorted(scores, key=scores.__getitem__, reverse=True)]


def search_hybrid(
    ctx: RagContext, queries: Sequence[str], k: int, filters: Filters | None = None
) -> list[Document]:
    """Meaning and exact words together, for every query."""
    return fuse([search(ctx, q, k, filters) for q in queries for search in (search_vector, search_keyword)])


def rerank(queries: Sequence[str], documents: Sequence[Document], k: int) -> list[Document]:
    """Reorder by a cross-encoder, which reads query and passage together.

    With several queries a document keeps its best score, so evidence for one part of a question is
    not pushed out by evidence for another.
    """
    if not documents:
        return []
    texts = [searchable_text(doc) for doc in documents]
    per_query = [
        [
            _CITED if cited_by(query, doc.metadata.get("section", "")) else score
            for doc, score in zip(documents, encoders.relevance_model().score(query, texts), strict=True)
        ]
        for query in queries
    ]
    best = [max(scores) for scores in zip(*per_query, strict=True)]
    ranked = sorted(zip(best, documents, strict=True), key=lambda pair: -pair[0])
    return [_with_score(doc, score) for score, doc in ranked[:k]]


def compress(queries: Sequence[str], documents: Sequence[Document]) -> tuple[list[Document], float]:
    """Drop sentences that no query needs. Returns the documents and the share of text that was kept.

    A sentence stays when it scores close to the best one for some query. Documents without any such
    sentence are dropped entirely.
    """
    sentences = [
        (number, sentence, in_context(sentence, doc.metadata))
        for number, doc in enumerate(documents)
        for sentence in (
            [doc.page_content] if doc.metadata.get("atomic") else split_sentences(doc.page_content)
        )
    ]
    if not sentences:
        return [], 1.0
    kept: set[int] = set()
    # Each part of a question needs its own sentences, so a query with several parts is taken apart.
    for goal in dict.fromkeys(part.text for query in queries for part in decompose(query)):
        scores = encoders.relevance_model().score(goal, [text for _, _, text in sentences])
        threshold = max(IRRELEVANT, max(scores) - _COMPRESSION_MARGIN)
        for position, score in enumerate(scores):
            if score >= threshold or cited_by(
                goal, documents[sentences[position][0]].metadata.get("section", "")
            ):
                kept.add(position)
                if asks_for_procedure(goal):  # the consequence usually stands in the next sentence
                    kept.add(position + 1)
    compressed = []
    for number, doc in enumerate(documents):
        text = "\n".join(
            s for position, (n, s, _) in enumerate(sentences) if n == number and position in kept
        )
        if text:
            compressed.append(doc.model_copy(update={"page_content": text}))
    size = sum(len(doc.page_content) for doc in documents)
    return compressed, sum(len(doc.page_content) for doc in compressed) / size


def _with_score(doc: Document, score: float) -> Document:
    return doc.model_copy(update={"metadata": doc.metadata | {"score": round(score, 4)}})
