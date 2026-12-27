"""The decisions a RAG architecture has to make, independent of what makes them.

Every graph in ``apps.rag.architectures`` talks to this interface only. ``LocalReasoner`` answers
with small models and rules, offline; ``LLMReasoner`` answers with any LangChain chat model.
The schemas double as structured-output contracts for the LLM. They stick to flat lists on
purpose: some providers silently return empty objects for dictionary-typed fields.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, Field

Grade = Literal["correct", "ambiguous", "incorrect"]
Strategy = Literal["direct", "vector", "keyword", "agentic", "graph"]
Source = Literal["vector", "keyword", "sql", "graph"]

NOT_FOUND = "I could not find this in the knowledge base."


class Draft(BaseModel):
    """An answer grounded in numbered documents, cited inline as [1], [2]."""

    answered: bool = Field(description="False when the documents do not contain the answer.")
    text: str = Field(description="The answer, with a [n] citation after each claim.")


class Decision(BaseModel):
    """A yes/no judgement with the reason behind it."""

    value: bool
    reason: str = Field(description="One short sentence.")


class Route(BaseModel):
    """Which retrieval strategy fits the question."""

    strategy: Strategy
    reason: str = Field(description="One short sentence.")


class ModuleCall(BaseModel):
    """One retrieval module to run and the query to give it."""

    module: Source
    query: str


class AgentStep(BaseModel):
    """The agent's next move: search one source, or stop because the evidence is enough or exhausted."""

    action: Literal["search", "finish"]
    source: Source = Field(default="vector", description="Ignored when action is 'finish'.")
    query: str = Field(default="", description="What to search for. Empty when action is 'finish'.")
    sufficient: bool = Field(default=False, description="True when the evidence answers the whole question.")
    reason: str = Field(description="One short sentence.")


class Critique(BaseModel):
    """Self-RAG reflection on a drafted answer."""

    supported: bool = Field(description="Every claim in the answer is backed by the documents.")
    useful: bool = Field(description="The answer addresses the question that was asked.")
    reason: str = Field(description="One short sentence naming the problem, or why there is none.")


class Triple(BaseModel):
    """One relationship between two named things."""

    subject: str
    subject_kind: str = Field(
        description="company, person, team, product, component, account, device, place..."
    )
    relation: str = Field(description="UPPER_SNAKE_CASE verb phrase, for example SUPPLIES or REPORTS_TO.")
    object: str
    object_kind: str
    detail: str = Field(default="", description="Qualifier such as an amount, a share or a material.")


class ImageReading(BaseModel):
    """What an image shows, written so that it can be searched."""

    kind: Literal["chart", "diagram", "table", "image"]
    description: str = Field(description="All text, labels, values and connections visible in the image.")


class SqlCatalog(BaseModel):
    """What the SQL source offers: a schema for an LLM, and vetted queries for offline use."""

    db_schema: str
    metrics: list["Metric"]


class Metric(BaseModel):
    """A vetted query with typical questions it answers, so it can be chosen without an LLM."""

    name: str
    examples: list[str]
    sql: str
    date_column: str = ""


class Reasoner(ABC):
    """Everything the nine architectures delegate to a model."""

    name: str

    # --- Before retrieval ---------------------------------------------------

    @abstractmethod
    def rewrite(self, question: str, glossary: Mapping[str, str]) -> list[str]:
        """Search queries for the question: cleaned up, expanded and split into parts."""

    @abstractmethod
    def choose_filters(self, question: str, facets: Mapping[str, set]) -> dict[str, str | int]:
        """Metadata constraints the question states, limited to values that exist in the collection."""

    @abstractmethod
    def needs_retrieval(self, question: str) -> Decision:
        """Whether the question can only be answered from documents."""

    @abstractmethod
    def route(self, question: str, entities: Sequence[str], catalog: SqlCatalog) -> Route:
        """The strategy that fits the question.

        ``entities`` are known graph nodes it mentions. ``catalog`` says what the database can answer.
        """

    @abstractmethod
    def plan_modules(
        self, question: str, entities: Sequence[str], modules: Sequence[Source]
    ) -> list[ModuleCall]:
        """Which of the available retrieval modules to combine, and what to ask each one."""

    @abstractmethod
    def next_step(
        self,
        question: str,
        evidence: Sequence[Document],
        history: Sequence[AgentStep],
        entities: Sequence[str],
    ) -> AgentStep:
        """The agent's next move, given what it has found and tried so far."""

    @abstractmethod
    def choose_modalities(self, question: str, available: Sequence[str]) -> list[str]:
        """Kinds of content the question points at, such as "chart" or "audio". All of them when it names none."""

    @abstractmethod
    def write_sql(self, question: str, catalog: SqlCatalog) -> str | None:
        """A SELECT statement that answers the question, or None when the database cannot."""

    # --- After retrieval ----------------------------------------------------

    @abstractmethod
    def grade(self, question: str, documents: Sequence[Document]) -> list[Grade]:
        """How well each document answers the question."""

    @abstractmethod
    def answer(self, question: str, documents: Sequence[Document], feedback: str = "") -> Draft:
        """An answer that uses only the documents. ``feedback`` says why an earlier draft was rejected."""

    @abstractmethod
    def answer_directly(self, question: str) -> Draft:
        """An answer without any documents."""

    @abstractmethod
    def critique(self, question: str, answer: str, documents: Sequence[Document]) -> Critique:
        """Whether the answer is supported by the documents and answers the question."""

    # --- During ingestion ---------------------------------------------------

    @abstractmethod
    def extract_triples(self, text: str) -> list[Triple]:
        """Entities and relationships stated in the text."""

    def read_image(self, image: bytes, ocr_text: str) -> ImageReading | None:
        """A description of the image, or None when the reasoner cannot see."""
        return None
