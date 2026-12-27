import msgspec
from django_bolt import Router

from apps.knowledge.models import Collection, Document
from apps.reasoning import get_reasoner

router = Router(tags=["System"])


class Health(msgspec.Struct):
    status: str
    reasoner: str
    collections: int
    documents: int


@router.get("/health")
async def health() -> Health:
    """Whether the service and its database respond, and which reasoner is active."""
    return Health(
        status="ok",
        reasoner=get_reasoner().name,
        collections=await Collection.objects.acount(),
        documents=await Document.objects.acount(),
    )
