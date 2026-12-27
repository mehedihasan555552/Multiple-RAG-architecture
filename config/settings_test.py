"""Settings for the test suite: throwaway databases, uploads and vector index, always offline."""

import tempfile
from pathlib import Path

from config.settings import *  # noqa: F403
from config.settings import DATABASES, RAG

_TMP = Path(tempfile.mkdtemp(prefix="multi-rag-tests-"))

# File-backed test databases. LangGraph runs nodes on worker threads, and an in-memory SQLite
# database is not visible to connections that other threads open.
DATABASES["default"]["TEST"] = {"NAME": _TMP / "knowledge.sqlite3"}
DATABASES["analytics"]["TEST"] = {"NAME": _TMP / "analytics.sqlite3"}

MEDIA_ROOT = _TMP / "media"
RAG = RAG | {
    "LLM": "local",
    "API_KEYS": [],
    "CHROMA_URL": "",
    "CHROMA_PATH": _TMP / "chroma",
    "TAVILY_API_KEY": "",
}
PASSWORD_HASHERS = ["django.contrib.auth.hashers.MD5PasswordHasher"]
