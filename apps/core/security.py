"""API-key protection, checked by django-bolt in Rust before any Python handler runs."""

from django.conf import settings
from django_bolt.auth import APIKeyAuthentication, IsAuthenticated


def route_protection() -> dict:
    """Keyword arguments for a Router: require a key when RAG_API_KEYS is set, stay open otherwise.

    Running open with DEBUG off is reported by the system check in apps.core.checks.
    """
    keys = settings.RAG["API_KEYS"]
    if not keys:
        return {}
    return {"auth": [APIKeyAuthentication(api_keys=set(keys))], "guards": [IsAuthenticated()]}
