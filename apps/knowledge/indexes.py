"""The three ways to look things up: by meaning, by exact words and by relationship."""

import re
import threading
from collections.abc import Collection, Iterable, Mapping, Sequence
from itertools import islice, pairwise, takewhile

import chromadb
import networkx as nx
from chromadb.api.shared_system_client import SharedSystemClient
from chromadb.errors import NotFoundError as MissingIndexError
from django.conf import settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from apps.core.errors import NotFoundError
from apps.core.text import normalise, stem, tokenize
from apps.reasoning import encoders
from apps.reasoning.signals import mentions, relations_asked_for

Filters = Mapping[str, str | int]
Hit = tuple[int, float]  # chunk id, score


def searchable_text(doc: Document) -> str:
    """A passage with its title and heading, because "It lasts 24 months." means nothing alone."""
    meta = doc.metadata
    return "\n".join(filter(None, [meta["title"], meta.get("section"), doc.page_content]))


def matches(doc: Document, filters: Filters) -> bool:
    return all(doc.metadata.get(key) == value for key, value in filters.items())


# --- By meaning -----------------------------------------------------------------------------------

_client_lock = threading.Lock()
_client: chromadb.ClientAPI | None = None


def chroma_client(*, reopen: bool = False) -> chromadb.ClientAPI:
    """The process-wide Chroma client.

    An embedded index keeps its state in memory, so a process does not see what another process
    wrote until the index is reopened. Queries already running keep their old handle and finish.
    """
    global _client
    with _client_lock:
        if settings.RAG["CHROMA_URL"]:
            if _client is None:
                url = re.match(r"(https?)://([^:/]+)(?::(\d+))?", settings.RAG["CHROMA_URL"])
                if not url:
                    raise ValueError("CHROMA_URL must look like http://host:port")
                secure = url[1] == "https"
                _client = chromadb.HttpClient(url[2], int(url[3] or (443 if secure else 8000)), ssl=secure)
        elif _client is None or reopen:
            SharedSystemClient.clear_system_cache()
            _client = chromadb.PersistentClient(
                path=str(settings.RAG["CHROMA_PATH"]),
                settings=chromadb.Settings(anonymized_telemetry=False),
            )
        return _client


class VectorIndex:
    """Embeddings of every passage in one collection, stored in Chroma."""

    def __init__(self, collection_uid: str, *, reopen: bool = False):
        self._store = Chroma(
            client=chroma_client(reopen=reopen),
            collection_name=f"kb-{collection_uid}",
            embedding_function=encoders.embeddings(),
            collection_configuration={"hnsw": {"space": "cosine"}},
        )

    def add(self, documents: Sequence[Document]) -> None:
        self._store.add_texts(
            texts=[searchable_text(d) for d in documents],
            metadatas=[
                {k: v for k, v in d.metadata.items() if isinstance(v, str | int | float)} for d in documents
            ],
            ids=[str(d.metadata["chunk_id"]) for d in documents],
        )

    def remove(self, chunk_ids: Iterable[int]) -> None:
        if ids := [str(i) for i in chunk_ids]:
            self._store.delete(ids=ids)

    def drop(self) -> None:
        self._store.delete_collection()

    def search(self, query: str, k: int, filters: Filters | None = None) -> list[Hit]:
        where = [{key: value} for key, value in (filters or {}).items()]
        try:
            found = self._store.similarity_search_with_score(
                query, k=k, filter=({"$and": where} if len(where) > 1 else where[0]) if where else None
            )
        except MissingIndexError as exc:
            raise NotFoundError("The collection was deleted while this question was being answered.") from exc
        return [(int(doc.id), 1 - distance) for doc, distance in found]


# --- By exact words ---------------------------------------------------------------------------------


class KeywordIndex:
    """BM25 over passages. Finds clause numbers and codes that embeddings blur together."""

    def __init__(self, documents: Sequence[Document]):
        self._documents = documents
        # The heading counts twice, so a clause ranks above passages that merely refer to it.
        tokens = [tokenize(searchable_text(d)) + tokenize(d.metadata.get("section", "")) for d in documents]
        self._bm25 = BM25Okapi(tokens) if any(tokens) else None

    def search(self, query: str, k: int, filters: Filters | None = None) -> list[Hit]:
        terms = tokenize(query)
        if self._bm25 is None or not terms:
            return []
        scored = zip(self._documents, self._bm25.get_scores(terms), strict=True)
        hits = [(d.metadata["chunk_id"], float(s)) for d, s in scored if s > 0 and matches(d, filters or {})]
        return sorted(hits, key=lambda hit: -hit[1])[:k]


# --- By relationship --------------------------------------------------------------------------------

_SHARED = re.compile(r"\b(?:shar(?:e|es|ed|ing)|same|common)\b", re.I)
_WHO = re.compile(r"\bwho(?:m|se)?\b", re.I)
_MAX_PATHS = 40
_MAX_CONNECTIONS = 8


class KnowledgeGraph:
    """Entities and relationships, held as a directed multigraph."""

    def __init__(
        self, entities: Iterable[tuple[int, str, str]], relations: Iterable[tuple[int, int, str, str, int]]
    ):
        """``entities`` are (id, name, kind); ``relations`` are (source, target, kind, detail, chunk id)."""
        self._graph = nx.MultiDiGraph()
        for node, name, kind in entities:
            self._graph.add_node(node, name=name, kind=kind)
        for source, target, kind, detail, chunk_id in relations:
            self._graph.add_edge(source, target, kind=kind, detail=detail, chunk_id=chunk_id)
        self._by_name = {data["name"]: node for node, data in self._graph.nodes(data=True)}
        self.kinds = {data["kind"] for _, data in self._graph.nodes(data=True)}

    @property
    def names(self) -> list[str]:
        return list(self._by_name)

    def __len__(self) -> int:
        return len(self._graph)

    def link(self, question: str) -> list[str]:
        """Entities the question mentions, by full name or by a first name that fits only one of them."""
        found = mentions(question, self._by_name)
        words = set(re.findall(r"\b[A-Z][a-z]+\b", question)) - {w for name in found for w in name.split()}
        for word in sorted(words):
            candidates = [n for n in self._by_name if word in n.split()]
            if len(candidates) == 1 and candidates[0] not in found:
                found.append(candidates[0])
        return found

    def search(self, question: str, hops: int) -> list[Document]:
        """Relationship paths that are relevant to the question, each written out as sentences."""
        names = self.link(question)
        nodes = [self._by_name[name] for name in names]
        if len(nodes) > 1:
            paths = [p for a, b in pairwise(nodes) for p in self._paths_between(a, b, hops + 1)]
            label = f"Connections between {' and '.join(names[:2])}"
        elif not nodes:
            return []
        elif _SHARED.search(question):
            paths = self._paths_to_peers(nodes[0])
            label = f"What {names[0]} has in common with others"
        else:
            return self._chains_from(nodes[0], question, hops)
        return [self._describe(path, label) for path in paths]

    def neighbourhood(self, name: str, hops: int) -> tuple[list[dict], list[dict]]:
        """Nodes and edges around an entity, for display."""
        if name not in self._by_name:
            return [], []
        nearby = nx.ego_graph(self._graph, self._by_name[name], radius=hops, undirected=True)
        nodes = [dict(data) for _, data in nearby.nodes(data=True)]
        label = nearby.nodes(data="name")
        edges = [
            {"source": label[a], "target": label[b], "kind": e["kind"], "detail": e["detail"]}
            for a, b, e in nearby.edges(data=True)
        ]
        return nodes, edges

    def _paths_between(self, a: int, b: int, cutoff: int) -> list[list[int]]:
        """Connections in any direction, shortest first. The longer ones often matter most: two
        accounts that never paid each other may still share an address."""
        undirected = nx.Graph(self._graph.to_undirected(as_view=True))
        try:
            routes = nx.shortest_simple_paths(undirected, a, b)
            return list(islice(takewhile(lambda path: len(path) <= cutoff + 1, routes), _MAX_CONNECTIONS))
        except nx.NetworkXNoPath:
            return []

    def _paths_to_peers(self, node: int) -> list[list[int]]:
        """Other entities that point at the same thing with the same relationship: a shared device or address."""
        paths = []
        for _, shared, edge in self._graph.out_edges(node, data=True):
            for peer, _, other in self._graph.in_edges(shared, data=True):
                if peer != node and other["kind"] == edge["kind"] and [node, shared, peer] not in paths:
                    paths.append([node, shared, peer])
        return paths

    def _chains_from(self, node: int, question: str, hops: int) -> list[Document]:
        """Chains that keep one direction: everything downstream of the entity, or everything upstream.

        Zigzag paths are left out. Two customers of one supplier do not depend on each other.
        """
        name = self._graph.nodes[node]["name"]
        label = f"Relationships of {name}"
        chains = self._extend([node], hops, forward=True) + self._extend([node], hops, forward=False)

        # Narrow down step by step, and ignore a criterion that nothing satisfies.
        named_kinds = self._kinds_named(question)
        wanted = named_kinds | ({"person", "company"} if _WHO.search(question) else set())
        relations = relations_asked_for(question)
        of_kind = [c for c in chains if any(self._graph.nodes[n]["kind"] in wanted for n in c[1:])]
        chains = of_kind or chains
        # Best are chains made of the asked relationship only, then those that contain it somewhere.
        asked = [[bool(relations & step) for step in self._relations_along(c)] for c in chains]
        for fits in (all, any):
            if matching := [c for c, steps in zip(chains, asked, strict=True) if fits(steps)]:
                chains = matching
                break
        found = [self._describe(chain, label, relations) for chain in chains[:_MAX_PATHS]]

        if named_kinds and of_kind:
            # "Which products ...?" asks for a list, so state it once instead of only implying it.
            reached = (self._graph.nodes[n] for chain in chains for n in chain[1:])
            names = dict.fromkeys(data["name"] for data in reached if data["kind"] in named_kinds)
            kinds = " and ".join(sorted(named_kinds)).capitalize()
            chunk_ids = list(dict.fromkeys(i for doc in found for i in doc.metadata["chunk_ids"]))
            summary = f"{kinds} linked to {name}: {', '.join(names)}."
            listing = self._passage(summary, label, [name, *names], chunk_ids)
            listing.metadata["lists_all"] = True
            found.insert(0, listing)
        return found

    def _extend(self, path: list[int], hops: int, *, forward: bool) -> list[list[int]]:
        """Every chain of up to ``hops`` steps that cannot be extended further."""
        step = self._graph.successors if forward else self._graph.predecessors
        following = [n for n in step(path[-1]) if n not in path] if len(path) <= hops else []
        if not following:
            return [path] if len(path) > 1 else []
        return [chain for n in following for chain in self._extend([*path, n], hops, forward=forward)]

    def _kinds_named(self, question: str) -> set[str]:
        """Entity kinds the question asks for by name, for example "which products"."""
        words = {stem(w) for w in re.findall(r"[a-z]+", question.lower())}
        return {kind for kind in self.kinds if stem(kind) in words}

    def _edges_between(self, a: int, b: int) -> tuple[int, int, list[dict]]:
        source, target = (a, b) if self._graph.has_edge(a, b) else (b, a)
        return source, target, list(self._graph.get_edge_data(source, target).values())

    def _relations_along(self, path: list[int]) -> list[set[str]]:
        """The kinds of relationship at each step of a path."""
        return [{edge["kind"] for edge in self._edges_between(a, b)[2]} for a, b in pairwise(path)]

    def _describe(self, path: list[int], label: str, relations: Collection[str] = ()) -> Document:
        """Write a path as sentences. Two entities can be related in several ways; the asked one wins."""
        sentences, chunk_ids = [], []
        for a, b in pairwise(path):
            source, target, edges = self._edges_between(a, b)
            for edge in [e for e in edges if e["kind"] in relations] or edges:
                left, right = self._graph.nodes[source], self._graph.nodes[target]
                detail = f" ({edge['detail']})" if edge["detail"] else ""
                verb = edge["kind"].lower().replace("_", " ")
                sentence = f"{left['name']} {verb} {right['name']}{detail}."
                if sentence not in sentences:
                    sentences.append(sentence)
                    chunk_ids.append(edge["chunk_id"])
        names = [self._graph.nodes[n]["name"] for n in path]
        return self._passage(" ".join(sentences), label, names, list(dict.fromkeys(chunk_ids)))

    @staticmethod
    def _passage(text: str, label: str, names: list[str], chunk_ids: list[int]) -> Document:
        return Document(
            text,
            metadata={
                "title": "Knowledge graph",
                "section": label,
                "path": names,
                "chunk_ids": chunk_ids,
                "retriever": "graph",
                "modality": "text",
                "atomic": True,
            },
        )


def entity_key(name: str) -> str:
    return normalise(name)
