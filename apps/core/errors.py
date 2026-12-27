"""Expected failures. The API turns each one into a clean JSON error with the given status."""


class DomainError(Exception):
    status = 400


class NotFoundError(DomainError):
    status = 404


class UnsupportedDocumentError(DomainError):
    status = 415


class UnreadableDocumentError(DomainError):
    status = 422


class ReasoningError(DomainError):
    """The language model failed, declined, or returned something unusable."""

    status = 502
