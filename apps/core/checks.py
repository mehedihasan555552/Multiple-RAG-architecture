from django.conf import settings
from django.core.checks import Error, register


@register()
def api_keys_required_in_production(app_configs, **kwargs):
    if settings.DEBUG or settings.RAG["API_KEYS"]:
        return []
    return [
        Error(
            "The API would accept uploads and queries from anyone.",
            hint="Set RAG_API_KEYS to a comma-separated list of keys when DJANGO_DEBUG is false.",
            id="core.E001",
        )
    ]
