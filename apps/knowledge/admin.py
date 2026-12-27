from django.contrib import admin

from .models import Chunk, Collection, Document, Entity, Relation


class ReadOnlyAdmin(admin.ModelAdmin):
    """Rows here are derived from ingested files. Editing them by hand would leave the vector index behind."""

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(Collection)
class CollectionAdmin(ReadOnlyAdmin):
    list_display = ["name", "slug", "created_at"]


@admin.register(Document)
class DocumentAdmin(ReadOnlyAdmin):
    list_display = ["title", "collection", "source", "metadata", "created_at"]
    list_filter = ["collection"]
    search_fields = ["title", "source"]


@admin.register(Chunk)
class ChunkAdmin(ReadOnlyAdmin):
    list_display = ["document", "position", "modality", "section"]
    list_filter = ["modality", "document__collection"]
    search_fields = ["text"]


@admin.register(Entity)
class EntityAdmin(ReadOnlyAdmin):
    list_display = ["name", "kind", "collection"]
    list_filter = ["kind", "collection"]
    search_fields = ["name"]


@admin.register(Relation)
class RelationAdmin(ReadOnlyAdmin):
    list_display = ["source", "kind", "target", "detail"]
    list_filter = ["kind"]
    list_select_related = ["source", "target"]
