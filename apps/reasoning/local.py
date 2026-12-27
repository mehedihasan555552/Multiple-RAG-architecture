"""Offline reasoner: a cross-encoder, embeddings and explicit rules instead of a language model.

It makes the whole project run and be tested without an API key. Answers are extractive: they are
sentences copied from the evidence, so they cannot contain invented facts, but they are not
fluent, and questions phrased very differently from the documents are harder for it than for an LLM.
"""

import re
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from langchain_core.documents import Document

from apps.core.text import in_context, normalise, split_sentences, tokenize

from . import encoders, graph_rules
from . import signals as sig
from .base import (
    NOT_FOUND,
    AgentStep,
    Critique,
    Decision,
    Draft,
    Grade,
    ModuleCall,
    Reasoner,
    Route,
    Source,
    SqlCatalog,
    Triple,
)

# Cross-encoder logits. Passages that answer a question directly score above RELEVANT. Unrelated
# passages score below IRRELEVANT. Correct answers in different words often land in between, which
# is why Corrective RAG needs its "ambiguous" grade.
RELEVANT = 1.0
IRRELEVANT = -7.5

# Sentences this close to the best one are kept as part of the same answer.
_ANSWER_MARGIN = 2.0
_SENTENCES_PER_PART = 3
_COVERED_TERMS = 0.6
_SHARED_TOPIC = 0.5
_RUN_ON_LENGTH = 160
_METRIC_SIMILARITY = 0.7
_SUPPORTED_SHARE = 0.7

_CURRENT = re.compile(r"\b(?:current|currently|latest|newest|in force|today|now|up[- ]to[- ]date)\b", re.I)
_MODALITY_WORDS = {
    "table": re.compile(r"\b(?:tables?|spreadsheet|price list)\b", re.I),
    "chart": re.compile(r"\b(?:charts?|graph|plot)\b", re.I),
    "diagram": re.compile(r"\b(?:diagrams?|schematic)\b", re.I),
    "image": re.compile(r"\b(?:scan(?:ned|s)?|images?|pictures?|photos?)\b", re.I),
    "audio": re.compile(r"\b(?:audio|recordings?|call|podcast|spoken)\b", re.I),
    "video": re.compile(r"\b(?:videos?|on screen|clip|footage)\b", re.I),
}
_PERIOD = re.compile(r"\b(?:Q(?P<quarter>[1-4])\s+(?:of\s+)?)?(?P<year>20\d{2})\b", re.I)


def _full_text(doc: Document) -> str:
    """The passage with the context a reader would see: document title and section heading."""
    meta = doc.metadata
    return " ".join(
        filter(None, [meta.get("title"), meta.get("section"), str(meta.get("year") or ""), doc.page_content])
    )


def _segments(doc: Document) -> list[str]:
    """Units that can be quoted on their own. Graph paths and query results are quoted whole."""
    if doc.metadata.get("atomic"):
        return [doc.page_content]
    sentences = split_sentences(doc.page_content)
    if doc.metadata.get("modality") in ("audio", "video"):
        # Transcripts often run on with commas where a writer would put full stops.
        return [clause for s in sentences for clause in (s.split(", ") if len(s) > _RUN_ON_LENGTH else [s])]
    return sentences


class _Candidate(NamedTuple):
    """A sentence that may answer the question, with what surrounds it."""

    logit: float
    number: int  # position of the document in the evidence, starting at 1
    segment: str
    following: str
    in_context: str
    computed: bool  # a query result or a graph path


class LocalReasoner(Reasoner):
    name = "local"

    # --- Before retrieval ---------------------------------------------------

    def rewrite(self, question: str, glossary: Mapping[str, str]) -> list[str]:
        cleaned = sig.strip_courtesy(question)
        expansions = []
        for short, long in glossary.items():
            has_short = re.search(rf"\b{re.escape(short)}\b", cleaned, re.I)
            has_long = long.lower() in cleaned.lower()
            if has_short and not has_long:
                expansions.append(long)
            elif has_long and not has_short:
                expansions.append(short)
        first = f"{cleaned} ({', '.join(expansions)})" if expansions else cleaned
        parts = [part.text for part in sig.decompose(question)]
        return list(dict.fromkeys([first, *(parts if len(parts) > 1 else [])]))

    def choose_filters(self, question: str, facets: Mapping[str, set]) -> dict[str, str | int]:
        chosen: dict[str, str | int] = {}
        years = [int(m["year"]) for m in _PERIOD.finditer(question)]
        if len(set(years)) == 1 and years[0] in facets.get("year", ()):
            chosen["year"] = years[0]
        elif _CURRENT.search(question) and "current" in facets.get("status", ()):
            chosen["status"] = "current"
        words = set(tokenize(question))
        for key in ("domain", "doc_type"):
            named = [v for v in facets.get(key, ()) if set(tokenize(str(v).replace("_", " "))) <= words]
            if len(named) == 1:
                chosen[key] = named[0]
        return chosen

    def needs_retrieval(self, question: str) -> Decision:
        if sig.is_small_talk(question):
            return Decision(value=False, reason="Small talk needs no documents.")
        if sig.calculate(question):
            return Decision(value=False, reason="The question is a calculation.")
        return Decision(value=True, reason="The question asks for facts that should come from documents.")

    def route(self, question: str, entities: Sequence[str], catalog: SqlCatalog) -> Route:
        need = self.needs_retrieval(question)
        if not need.value:
            return Route(strategy="direct", reason=need.reason)
        if sig.is_comparison(question) or len(sig.decompose(question)) > 1:
            return Route(
                strategy="agentic", reason="The question has several parts that need separate searches."
            )
        if sig.cites_exact_reference(question):
            return Route(strategy="keyword", reason="The question cites an exact reference.")
        if entities and sig.asks_about_relationship(question):
            return Route(
                strategy="graph",
                reason=f"The question asks how {sig.join_names(entities)} relates to others.",
            )
        if sig.asks_for_aggregate(question) and self.write_sql(question, catalog):
            return Route(strategy="agentic", reason="The question needs figures from the business database.")
        return Route(strategy="vector", reason="The question asks for a fact from the documents.")

    def plan_modules(
        self, question: str, entities: Sequence[str], modules: Sequence[Source]
    ) -> list[ModuleCall]:
        calls: list[ModuleCall] = []
        for part in sig.decompose(question):
            wanted = self._source_order(part.text, entities)
            # A specialised source is backed up by vector search, because the wording alone cannot
            # tell whether that source really holds the answer.
            chosen = [m for m in wanted if m in modules][:2] or list(modules[:1])
            calls += [ModuleCall(module=m, query=part.text) for m in chosen]
        return list({(c.module, c.query): c for c in calls}.values())

    def next_step(
        self,
        question: str,
        evidence: Sequence[Document],
        history: Sequence[AgentStep],
        entities: Sequence[str],
    ) -> AgentStep:
        unanswered = []
        for part in sig.decompose(question):
            goal = part.text
            if part.open_reference and (bridge := self._bridge(question, evidence)):
                goal = f"{goal} ({bridge})"
            tried = {step.source for step in history if step.query == goal}
            # Evidence for another part may look good enough, so each part gets a search of its own.
            if tried and self._is_covered(goal, evidence):
                continue
            unanswered.append(goal)
            untried = [s for s in self._source_order(goal, entities) if s not in tried]
            if untried:
                verb = "Try another source for" if tried else "Look up"
                return AgentStep(action="search", source=untried[0], query=goal, reason=f'{verb} "{goal}".')
        if unanswered:
            reason = f"Every source was searched without finding: {'; '.join(unanswered)}."
            return AgentStep(action="finish", sufficient=False, reason=reason)
        return AgentStep(action="finish", sufficient=True, reason="Every part of the question has evidence.")

    def choose_modalities(self, question: str, available: Sequence[str]) -> list[str]:
        named = [m for m in available if m in _MODALITY_WORDS and _MODALITY_WORDS[m].search(question)]
        return named or list(available)

    def write_sql(self, question: str, catalog: SqlCatalog) -> str | None:
        if not catalog.metrics:
            return None
        model = encoders.embeddings()
        examples = [(metric, example) for metric in catalog.metrics for example in metric.examples]
        vectors = np.array(model.embed_documents([example for _, example in examples]))
        # Names would pull the question away from the examples, which are about suppliers in general.
        similarity = vectors @ np.array(model.embed_query(sig.without_names(question)))
        best = int(similarity.argmax())
        if similarity[best] < _METRIC_SIMILARITY:
            return None
        return _limit_to_period(examples[best][0].sql, examples[best][0].date_column, question)

    # --- After retrieval ----------------------------------------------------

    def grade(self, question: str, documents: Sequence[Document]) -> list[Grade]:
        parts = [part.text for part in sig.decompose(question)]
        return [max((self._grade(p, d) for p in parts), key=_GRADE_ORDER.index) for d in documents]

    def answer(self, question: str, documents: Sequence[Document], feedback: str = "") -> Draft:
        quotes: list[tuple[int, str]] = []
        missing = []
        for part in sig.decompose(question):
            goal = part.text
            if part.open_reference and (bridge := self._bridge(question, documents)):
                goal = f"{goal} ({bridge})"
            found = self._quote(goal, documents)
            quotes += [quote for quote in found if quote not in quotes]
            if not found:
                missing.append(goal)
        if not quotes:
            return Draft(answered=False, text=NOT_FOUND)
        text = " ".join(f"{_as_sentence(segment)} [{index}]" for index, segment in quotes)
        if missing:
            text += f" Not found in the knowledge base: {'; '.join(missing)}."
        return Draft(answered=True, text=text)

    def answer_directly(self, question: str) -> Draft:
        if result := sig.calculate(question):
            return Draft(answered=True, text=f"The result is {result}.")
        if sig.is_small_talk(question):
            return Draft(
                answered=True, text="Hello! Ask me anything about the documents in this knowledge base."
            )
        return Draft(
            answered=False,
            text="Answering this without documents needs a language model. Set RAG_LLM to enable one.",
        )

    def critique(self, question: str, answer: str, documents: Sequence[Document]) -> Critique:
        evidence = " ".join(map(_full_text, documents))
        known_words, known_text = set(tokenize(evidence)), normalise(evidence)
        for sentence in split_sentences(re.sub(r"\s*\[\d+\]", "", answer)):
            words = tokenize(sentence)
            unknown = [a.text for a in sig.anchors(sentence) if not a.found_in(known_text)]
            numbers = [w for w in words if w[0].isdigit() and w not in known_words]
            if unknown or numbers:
                return Critique(
                    supported=False,
                    useful=True,
                    reason=f"Not in the evidence: {', '.join(unknown or numbers)}.",
                )
            if words and sum(w in known_words for w in words) / len(words) < _SUPPORTED_SHARE:
                return Critique(supported=False, useful=True, reason=f'No support for: "{sentence}"')
        on_topic = encoders.relevance_model().score(question, [answer])[0] >= IRRELEVANT
        if not on_topic and not _find_clause(question, documents):
            return Critique(supported=True, useful=False, reason="The answer does not address the question.")
        return Critique(supported=True, useful=True, reason="Every sentence is backed by the evidence.")

    # --- During ingestion ---------------------------------------------------

    def extract_triples(self, text: str) -> list[Triple]:
        return graph_rules.extract_triples(text)

    # --- Helpers ------------------------------------------------------------

    def _source_order(self, goal: str, entities: Sequence[str]) -> list[Source]:
        """Sources worth trying for one part of a question, most promising first."""
        order: list[Source] = []
        if sig.asks_for_aggregate(goal):
            order.append("sql")
        if sig.asks_about_relationship(goal) and sig.mentions(goal, entities):
            order.append("graph")
        if sig.cites_exact_reference(goal):
            order.append("keyword")
        return [*order, *(s for s in ("vector", "keyword") if s not in order)]

    def _anchored(self, goal: str, documents: Sequence[Document]) -> list[tuple[int, Document]]:
        """The documents that mention every name, code and year in the goal.

        Empty when some anchor appears nowhere: the knowledge base then knows nothing about it,
        however similar the passages look.
        """
        numbered = list(enumerate(documents, start=1))
        # "Termination notice ..." starts with an ordinary word, "Castellan notice ..." with a name.
        # Ordinary words also occur in lower case.
        seen = set(re.findall(r"\b[a-z][\w-]*", " ".join(doc.page_content for doc in documents)))
        needed = [a for a in sig.anchors(goal) if not (a.uncertain and a.text.lower() in seen)]
        if not needed:
            return numbered
        hits = {i: {a for a in needed if a.found_in(normalise(_full_text(doc)))} for i, doc in numbered}
        if set().union(*hits.values()) != set(needed):
            return []
        # Names count before years: a report about 2025 says nothing about the supplier in question.
        rank = {i: (sum(a.is_name for a in found), len(found)) for i, found in hits.items()}
        return [(i, doc) for i, doc in numbered if rank[i] == max(rank.values())]

    def _rank(self, goal: str, documents: Sequence[tuple[int, Document]]) -> list[_Candidate]:
        """Every sentence that could answer the goal, best first."""
        candidates = []
        documents_by_number = dict(documents)
        for number, doc in documents:
            segments = _segments(doc)
            for segment, following in zip(segments, [*segments[1:], ""], strict=True):
                computed = bool(doc.metadata.get("atomic"))
                candidates.append(
                    _Candidate(0.0, number, segment, following, in_context(segment, doc.metadata), computed)
                )
        if not candidates:
            return []
        logits = encoders.relevance_model().score(goal, [c.in_context for c in candidates])
        scored = [c._replace(logit=logit) for c, logit in zip(candidates, logits, strict=True)]
        usable = [c for c in scored if self._could_be_the_answer(goal, c)]
        # A graph search that lists everything it reached states the answer better than any single path.
        return sorted(
            usable, key=lambda c: (not documents_by_number[c.number].metadata.get("lists_all"), -c.logit)
        )

    @staticmethod
    def _could_be_the_answer(goal: str, candidate: _Candidate) -> bool:
        """A clearly relevant sentence always counts. A doubtful one has to pass two sanity checks."""
        if candidate.logit >= RELEVANT:
            return True
        if candidate.logit < IRRELEVANT or not sig.could_answer(goal, candidate.segment):
            return False
        # Sharing only the name is not enough: "The Rotterdam plant opens in May" is about the plant,
        # but it does not say how many parking spaces the plant has.
        names = {token for anchor in sig.anchors(goal) for token in tokenize(anchor.text)}
        topic = set(tokenize(goal)) - names
        if not names or not topic or candidate.computed:
            return True
        return len(topic & set(tokenize(candidate.in_context))) / len(topic) >= _SHARED_TOPIC

    def _best(self, goal: str, documents: Sequence[Document]) -> list[_Candidate]:
        """Ranked sentences, with evidence that was computed for this question first.

        A query result or a graph path answers precisely what was asked, so it beats a passage that
        merely mentions the same things.
        """
        anchored = self._anchored(goal, documents)
        computed_by = {"sql"} if sig.asks_for_aggregate(goal) else set()
        if sig.asks_about_relationship(goal):
            computed_by.add("graph")
        computed = [(i, doc) for i, doc in anchored if doc.metadata.get("retriever") in computed_by]
        return self._rank(goal, computed) or self._rank(goal, anchored)

    def _quote(self, goal: str, documents: Sequence[Document]) -> list[tuple[int, str]]:
        """The sentences that answer the goal, as (document number, sentence)."""
        if clause := _find_clause(goal, documents):
            number, doc = clause
            return [(number, segment) for segment in _segments(doc)]
        ranked = self._best(goal, documents)
        if not ranked:
            return []
        first = ranked[0]
        quotes = [(first.number, first.segment)]
        if sig.asks_for_procedure(goal) and first.following:
            quotes.append((first.number, first.following))
        for other in ranked[1:_SENTENCES_PER_PART]:
            if other.logit >= first.logit - _ANSWER_MARGIN and (other.computed or other.logit >= RELEVANT):
                quotes.append((other.number, other.segment))
        return list(dict.fromkeys(quotes))

    def _is_covered(self, goal: str, evidence: Sequence[Document]) -> bool:
        """Whether the evidence answers the goal, as opposed to being about the same subject."""
        if _find_clause(goal, evidence):
            return True
        ranked = self._best(goal, evidence)
        if not ranked:
            return False
        best, terms = ranked[0], set(tokenize(goal))
        shared = len(terms & set(tokenize(best.in_context))) / len(terms) if terms else 0
        return best.logit >= RELEVANT or (best.logit >= IRRELEVANT / 2 and shared >= _COVERED_TERMS)

    def _grade(self, goal: str, doc: Document) -> Grade:
        if _find_clause(goal, [doc]):
            return "correct"
        if not self._anchored(goal, [doc]):
            return "incorrect"
        logit = encoders.relevance_model().score(goal, [_full_text(doc)])[0]
        return "correct" if logit >= RELEVANT else "incorrect" if logit < IRRELEVANT else "ambiguous"

    def _bridge(self, question: str, evidence: Sequence[Document]) -> str | None:
        """The name or code that evidence for the first part of the question introduced."""
        first = sig.decompose(question)[0].text
        for _, segment in self._quote(first, evidence):
            if introduced := sig.names_introduced(segment, question):
                return introduced[0]
        return None


_GRADE_ORDER = ["incorrect", "ambiguous", "correct"]


def _find_clause(goal: str, documents: Sequence[Document]) -> tuple[int, Document] | None:
    """The passage whose heading is the clause, article or code that the goal cites."""
    cited = (
        pair
        for pair in enumerate(documents, start=1)
        if sig.cited_by(goal, pair[1].metadata.get("section", ""))
    )
    return next(cited, None)


def _as_sentence(segment: str) -> str:
    segment = segment.strip()
    segment = segment[:1].upper() + segment[1:]
    return segment if segment.endswith((".", "!", "?")) else f"{segment}."


def _limit_to_period(sql: str, date_column: str, question: str) -> str:
    """Restrict a vetted query to the year or quarter that the question names."""
    match = _PERIOD.search(question)
    if not match or not date_column:
        return sql
    from sqlglot import parse_one

    year, quarter = int(match["year"]), int(match["quarter"] or 0)
    start = f"{year}-{3 * quarter - 2:02d}-01" if quarter else f"{year}-01-01"
    end = f"{year}-{3 * quarter + 1:02d}-01" if quarter in (1, 2, 3) else f"{year + 1}-01-01"
    query = parse_one(sql, dialect="sqlite")
    return query.where(f"{date_column} >= '{start}'", f"{date_column} < '{end}'", dialect="sqlite").sql(
        "sqlite"
    )
