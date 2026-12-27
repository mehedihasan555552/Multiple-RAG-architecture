"""The nine architectures and what each one is for."""

from dataclasses import dataclass

from langgraph.graph.state import CompiledStateGraph

from apps.core.errors import NotFoundError

from . import adaptive, advanced, agentic, corrective, graph_rag, modular, multimodal, naive, self_rag


@dataclass(frozen=True)
class Architecture:
    slug: str
    name: str
    best_for: str
    how: str
    use_cases: tuple[str, ...]
    graph: CompiledStateGraph


ARCHITECTURES = {
    a.slug: a
    for a in (
        Architecture(
            "naive",
            "Naive RAG",
            "Simple document chatbots and FAQ systems",
            "Embeds the question, takes the nearest passages and answers from them.",
            ("PDF chatbot", "Basic company knowledge assistant", "Documentation Q&A"),
            naive.graph,
        ),
        Architecture(
            "advanced",
            "Advanced RAG",
            "Production-grade knowledge retrieval",
            "Rewrites the query, filters by metadata, searches by meaning and exact words, reranks and compresses.",
            ("Enterprise knowledge base", "Legal document search", "Banking policy assistant"),
            advanced.graph,
        ),
        Architecture(
            "modular",
            "Modular RAG",
            "Complex enterprise AI applications",
            "Plans which retrieval modules a question needs, runs them in parallel and merges the results.",
            (
                "Multi-domain AI platform",
                "Enterprise assistant",
                "SQL, vector search and knowledge graph combined",
            ),
            modular.graph,
        ),
        Architecture(
            "agentic",
            "Agentic RAG",
            "Multi-step research and complex questions",
            "Decides what to look up next, where to look, and when the evidence is sufficient.",
            (
                "AI research assistant",
                "Financial analysis",
                "Complex document comparison",
                "Investigative system",
            ),
            agentic.graph,
        ),
        Architecture(
            "graph",
            "Graph RAG",
            "Relationship-based knowledge retrieval",
            "Finds the entities in a question and follows their relationships through a knowledge graph.",
            (
                "Financial relationship analysis",
                "Fraud investigation",
                "Supply chain dependencies",
                "Organizational knowledge discovery",
            ),
            graph_rag.graph,
        ),
        Architecture(
            "corrective",
            "Corrective RAG",
            "Improving retrieval reliability",
            "Grades the retrieved passages, repairs weak results with a wider search and declines when nothing holds up.",
            (
                "Legal AI",
                "Regulatory research",
                "Enterprise knowledge system",
                "Application requiring reliable evidence",
            ),
            corrective.graph,
        ),
        Architecture(
            "self",
            "Self-RAG",
            "Evidence-aware generation",
            "Checks whether retrieval is needed, whether passages are relevant and whether the answer is supported.",
            ("Intelligent knowledge assistant", "Research application", "Evidence-based question answering"),
            self_rag.graph,
        ),
        Architecture(
            "adaptive",
            "Adaptive RAG",
            "Applications with different levels of question complexity",
            "Classifies the question and picks a direct answer, vector, keyword, agentic or graph retrieval.",
            ("Enterprise AI platform", "Multi-domain assistant", "Intelligent customer support"),
            adaptive.graph,
        ),
        Architecture(
            "multimodal",
            "Multimodal RAG",
            "Retrieving information from multiple data formats",
            "Searches text, tables, charts, diagrams, scans, audio and video, and cites pages and timestamps.",
            ("Financial reports", "Scientific research papers", "Technical manuals", "Scanned documents"),
            multimodal.graph,
        ),
    )
}


def get_architecture(slug: str) -> Architecture:
    if slug not in ARCHITECTURES:
        raise NotFoundError(
            f'There is no architecture named "{slug}". Use one of: {", ".join(ARCHITECTURES)}.'
        )
    return ARCHITECTURES[slug]
