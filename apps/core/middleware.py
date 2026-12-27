from django_bolt import JSON
from django_bolt.middleware import BaseMiddleware

from .errors import DomainError


class DomainErrorMiddleware(BaseMiddleware):
    """Answer expected failures, such as an unknown collection, with their own status and message."""

    async def process_request(self, request):
        try:
            return await self.get_response(request)
        except DomainError as exc:
            return JSON({"detail": str(exc)}, status_code=exc.status)
