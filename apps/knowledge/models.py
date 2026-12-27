import uuid

from django.db import models


class Collection(models.Model):
    """A searchable set of documents with its own vector index and knowledge graph."""

    slug = models.SlugField(unique=True)
    name = models.CharField(max_length=120)
    description = models.TextField(blank=True)
    # Names the vector index. Unlike the primary key it is never reused, even after a rollback.
    uid = models.UUIDField(default=uuid.uuid4, unique=True, editable=False)
    # The index before the last rebuild. It is kept until the next one, for runs that still read it.
    retired_uid = models.UUIDField(null=True, editable=False)
    # Replaced on every change. Each server process compares it with the revision it has loaded,
    # which is how a process notices documents that another process added.
    revision = models.UUIDField(default=uuid.uuid4, editable=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["slug"]

    def __str__(self) -> str:
        return self.name

    def touch(self) -> None:
        self.revision = uuid.uuid4()
        self.save(update_fields=["revision"])


class Modality(models.TextChoices):
    TEXT = "text", "Text"
    TABLE = "table", "Table"
    IMAGE = "image", "Image or scan"
    CHART = "chart", "Chart"
    DIAGRAM = "diagram", "Diagram"
    AUDIO = "audio", "Audio"
    VIDEO = "video", "Video"


class Document(models.Model):
    collection = models.ForeignKey(Collection, on_delete=models.CASCADE, related_name="documents")
    title = models.CharField(max_length=200)
    source = models.CharField(max_length=255, blank=True, help_text="Original file name")
    file = models.FileField(upload_to="documents/", blank=True)
    # Filterable attributes such as domain, doc_type, year and status.
    metadata = models.JSONField(default=dict, blank=True)
    checksum = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["title"]
        constraints = [
            models.UniqueConstraint(fields=["collection", "checksum"], name="unique_content_per_collection"),
        ]

    def __str__(self) -> str:
        return self.title


class Chunk(models.Model):
    """A passage small enough to embed and to quote."""

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="chunks")
    position = models.PositiveIntegerField()
    text = models.TextField()
    section = models.CharField(max_length=255, blank=True)
    modality = models.CharField(max_length=10, choices=Modality, default=Modality.TEXT)
    # Where to find the passage: page for PDFs, start and end seconds for recordings, asset for images.
    location = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["document_id", "position"]
        constraints = [
            models.UniqueConstraint(fields=["document", "position"], name="unique_position_per_document"),
        ]

    def __str__(self) -> str:
        return f"{self.document} #{self.position}"


class Entity(models.Model):
    """A node of the knowledge graph."""

    collection = models.ForeignKey(Collection, on_delete=models.CASCADE, related_name="entities")
    name = models.CharField(max_length=200)
    key = models.CharField(max_length=200, help_text="Normalised name, used to merge spellings")
    kind = models.CharField(max_length=40)

    class Meta:
        ordering = ["name"]
        verbose_name_plural = "entities"
        constraints = [
            models.UniqueConstraint(fields=["collection", "key"], name="unique_entity_per_collection")
        ]

    def __str__(self) -> str:
        return self.name


class Relation(models.Model):
    """A directed edge of the knowledge graph, with the passage that states it."""

    source = models.ForeignKey(Entity, on_delete=models.CASCADE, related_name="outgoing")
    target = models.ForeignKey(Entity, on_delete=models.CASCADE, related_name="incoming")
    kind = models.CharField(max_length=60)
    detail = models.CharField(max_length=200, blank=True)
    chunk = models.ForeignKey(Chunk, on_delete=models.CASCADE, related_name="relations")

    class Meta:
        ordering = ["id"]
        constraints = [
            models.UniqueConstraint(
                fields=["source", "target", "kind", "chunk"], name="unique_statement_per_chunk"
            ),
        ]

    def __str__(self) -> str:
        return f"{self.source} {self.kind} {self.target}"
