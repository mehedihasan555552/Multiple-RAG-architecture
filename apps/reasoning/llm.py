"""Reasoner backed by a LangChain chat model."""

import base64
import logging
from collections.abc import Iterable, Mapping, Sequence
from html import escape
from typing import TypeVar

from django.core.files.storage import default_storage
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from apps.core.errors import ReasoningError

from . import prompts
from .base import (
    AgentStep,
    Critique,
    Decision,
    Draft,
    Grade,
    ImageReading,
    ModuleCall,
    Reasoner,
    Route,
    Source,
    SqlCatalog,
    Triple,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

SOURCE_DESCRIPTIONS: dict[Source, str] = {
    "vector": "semantic search over document passages. Good for facts described in any wording",
    "keyword": "exact-term search over the same passages. Good for codes, clause numbers and rare names",
    "sql": "a business database with suppliers, purchase orders, quarterly results and support tickets. Good for "
    "counts, totals and rankings",
    "graph": "a knowledge graph of ownership, supply, reporting lines, accounts and system dependencies. Good for "
    "connections between named things",
}
_MAX_IMAGES = 3


# Reply shapes that only wrap a list. Structured output needs an object at the top level.
class _Queries(BaseModel):
    queries: list[str]


class _Filter(BaseModel):
    key: str
    value: str


class _Filters(BaseModel):
    filters: list[_Filter]


class _ModulePlan(BaseModel):
    calls: list[ModuleCall]


class _Grades(BaseModel):
    grades: list[Grade]


class _Triples(BaseModel):
    triples: list[Triple]


class _Sql(BaseModel):
    sql: str


class _Modalities(BaseModel):
    modalities: list[str]


def build_chat_model(spec: str, effort: str) -> BaseChatModel:
    """Create a chat model from a LangChain "provider:model" string."""
    options: dict = {"max_retries": 2, "timeout": 120}
    provider, _, model = spec.partition(":")
    if provider == "anthropic":
        options |= {"max_tokens": 16_000}
        if model.startswith(("claude-opus-5", "claude-sonnet-5", "claude-fable-5")):
            # These models always think, so depth is set through effort. When a safety classifier
            # declines a request, the API retries it on a suitable fallback model.
            options |= {
                "effort": effort,
                "betas": ["server-side-fallback-2026-07-01"],
                "model_kwargs": {"fallbacks": "default"},
            }
    return init_chat_model(spec, **options)


def format_documents(documents: Sequence[Document]) -> str:
    """Numbered documents. The numbers are what the model cites."""
    blocks = []
    for index, doc in enumerate(documents, start=1):
        meta = doc.metadata
        attributes = " ".join(
            f'{name}="{escape(str(meta[name]))}"'
            for name in ("title", "section", "page", "year")
            if meta.get(name)
        )
        blocks.append(
            f'<document index="{index}" {attributes}>\n{escape(doc.page_content, quote=False)}\n</document>'
        )
    return "\n".join(blocks) or "(none)"


def _bullets(items: Iterable[str]) -> str:
    return "\n".join(f"- {item}" for item in items) or "(none)"


class LLMReasoner(Reasoner):
    def __init__(
        self, spec: str, *, writer: BaseChatModel | None = None, decider: BaseChatModel | None = None
    ):
        self.name = spec
        # Writing answers and SQL deserves more thought than picking a route or grading a passage.
        self._writer = writer or build_chat_model(spec, effort="medium")
        self._decider = decider or writer or build_chat_model(spec, effort="low")

    def _ask(self, schema: type[T], messages, *, careful: bool = False) -> T:
        model = self._writer if careful else self._decider
        structured = model.with_structured_output(schema, method="json_schema", include_raw=True)
        for _ in range(2):
            try:
                reply = structured.invoke(messages)
            except Exception as exc:  # each provider raises its own exception types
                logger.exception("Language model request failed")
                raise ReasoningError(f"The language model request failed: {type(exc).__name__}.") from exc
            raw = reply["raw"]
            if raw.response_metadata.get("stop_reason") == "refusal" or raw.additional_kwargs.get("refusal"):
                raise ReasoningError("The language model declined to handle this request.")
            if reply["parsed"] is not None:
                return reply["parsed"]
            logger.warning("Unusable %s reply, asking again: %s", schema.__name__, reply["parsing_error"])
        raise ReasoningError("The language model returned a reply that does not match the expected format.")

    # --- Before retrieval ---------------------------------------------------

    def rewrite(self, question: str, glossary: Mapping[str, str]) -> list[str]:
        known = _bullets(f"{short}: {long}" for short, long in glossary.items())
        reply = self._ask(_Queries, prompts.REWRITE.format_messages(question=question, glossary=known))
        return [q for q in reply.queries if q.strip()][:4] or [question]

    def choose_filters(self, question: str, facets: Mapping[str, set]) -> dict[str, str | int]:
        available = _bullets(
            f"{key}: {', '.join(map(str, sorted(v, key=str)))}" for key, v in facets.items() if v
        )
        reply = self._ask(_Filters, prompts.FILTERS.format_messages(question=question, facets=available))
        # Accept only values that exist. The model sees them as text, so map back to the stored type.
        stored = {(key, str(value)): value for key, values in facets.items() for value in values}
        return {f.key: stored[f.key, f.value] for f in reply.filters if (f.key, f.value) in stored}

    def needs_retrieval(self, question: str) -> Decision:
        return self._ask(Decision, prompts.NEEDS_RETRIEVAL.format_messages(question=question))

    def route(self, question: str, entities: Sequence[str], catalog: SqlCatalog) -> Route:
        messages = prompts.ROUTE.format_messages(
            question=question, entities=", ".join(entities) or "none", schema=catalog.db_schema
        )
        return self._ask(Route, messages)

    def plan_modules(
        self, question: str, entities: Sequence[str], modules: Sequence[Source]
    ) -> list[ModuleCall]:
        messages = prompts.PLAN_MODULES.format_messages(
            question=question,
            entities=", ".join(entities) or "none",
            modules=_bullets(f"{m}: {SOURCE_DESCRIPTIONS[m]}" for m in modules),
        )
        calls = [c for c in self._ask(_ModulePlan, messages).calls if c.module in modules and c.query.strip()]
        return calls or [ModuleCall(module=modules[0], query=question)]

    def next_step(
        self,
        question: str,
        evidence: Sequence[Document],
        history: Sequence[AgentStep],
        entities: Sequence[str],
    ) -> AgentStep:
        messages = prompts.NEXT_STEP.format_messages(
            question=question,
            sources=_bullets(f"{name}: {text}" for name, text in SOURCE_DESCRIPTIONS.items()),
            history=_bullets(f"{step.source}: {step.query}" for step in history),
            documents=format_documents(evidence),
        )
        return self._ask(AgentStep, messages, careful=True)

    def choose_modalities(self, question: str, available: Sequence[str]) -> list[str]:
        messages = prompts.MODALITIES.format_messages(question=question, available=", ".join(available))
        chosen = [m for m in self._ask(_Modalities, messages).modalities if m in available]
        return chosen or list(available)

    def write_sql(self, question: str, catalog: SqlCatalog) -> str | None:
        messages = prompts.WRITE_SQL.format_messages(question=question, schema=catalog.db_schema)
        return self._ask(_Sql, messages, careful=True).sql.strip() or None

    # --- After retrieval ----------------------------------------------------

    def grade(self, question: str, documents: Sequence[Document]) -> list[Grade]:
        if not documents:
            return []
        messages = prompts.GRADE.format_messages(
            question=question, count=len(documents), documents=format_documents(documents)
        )
        grades = self._ask(_Grades, messages).grades
        # A missing grade must not promote a document, so the gap is filled with "ambiguous".
        return (grades + ["ambiguous"] * len(documents))[: len(documents)]

    def answer(self, question: str, documents: Sequence[Document], feedback: str = "") -> Draft:
        text = prompts.ANSWER.format(question=question, documents=format_documents(documents))
        if feedback:
            text += f"\n\nAn earlier draft was rejected for this reason: {feedback}"
        content: list = [{"type": "text", "text": text}]
        if (self._writer.profile or {}).get("image_inputs"):
            content += self._images(documents)
        return self._ask(Draft, [SystemMessage(prompts.SYSTEM), HumanMessage(content=content)], careful=True)

    def answer_directly(self, question: str) -> Draft:
        return self._ask(Draft, prompts.ANSWER_DIRECTLY.format_messages(question=question))

    def critique(self, question: str, answer: str, documents: Sequence[Document]) -> Critique:
        messages = prompts.CRITIQUE.format_messages(
            question=question, answer=answer, documents=format_documents(documents)
        )
        return self._ask(Critique, messages, careful=True)

    # --- During ingestion ---------------------------------------------------

    def extract_triples(self, text: str) -> list[Triple]:
        messages = prompts.EXTRACT_TRIPLES.format_messages(text=escape(text, quote=False))
        return self._ask(_Triples, messages).triples

    def read_image(self, image: bytes, ocr_text: str) -> ImageReading | None:
        if not (self._writer.profile or {}).get("image_inputs"):
            return None
        prompt = prompts.READ_IMAGE.format(ocr_text=escape(ocr_text, quote=False) or "(none)")
        message = HumanMessage(content=[_image_block(image), {"type": "text", "text": prompt}])
        return self._ask(ImageReading, [SystemMessage(prompts.SYSTEM), message], careful=True)

    @staticmethod
    def _images(documents: Sequence[Document]) -> list[dict]:
        """The original pictures behind the evidence, so the model can look instead of trusting OCR."""
        blocks: list[dict] = []
        for index, doc in enumerate(documents, start=1):
            asset = doc.metadata.get("asset")
            if not asset or len(blocks) >= 2 * _MAX_IMAGES:
                continue
            with default_storage.open(asset) as file:
                blocks += [
                    {"type": "text", "text": f"Image for document {index}:"},
                    _image_block(file.read()),
                ]
        return blocks


def _image_block(image: bytes) -> dict:
    mime_type = "image/png" if image.startswith(b"\x89PNG") else "image/jpeg"
    return {"type": "image", "base64": base64.b64encode(image).decode(), "mime_type": mime_type}
