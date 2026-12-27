"""Optional web search for Corrective RAG, through the Tavily API."""

import logging

import httpx
from django.conf import settings
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

URL = "https://api.tavily.com/search"


def search_web(query: str, limit: int = 3) -> list[Document]:
    """Web results, or nothing when no key is configured or the service is unavailable.

    The question leaves the system when this runs, so it stays off unless TAVILY_API_KEY is set.
    """
    key = settings.RAG["TAVILY_API_KEY"]
    if not key:
        return []
    try:
        response = httpx.post(
            URL,
            headers={"Authorization": f"Bearer {key}"},
            json={"query": query, "max_results": limit},
            timeout=15,
        )
        response.raise_for_status()
        return [
            Document(
                r["content"],
                metadata={"title": r["title"], "source": r["url"], "retriever": "web", "modality": "text"},
            )
            for r in response.json()["results"]
        ]
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        logger.warning("Web search failed, continuing without it", exc_info=True)
        return []
