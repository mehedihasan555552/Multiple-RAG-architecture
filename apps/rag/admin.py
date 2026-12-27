from django.contrib import admin

from .models import QueryRun


@admin.register(QueryRun)
class QueryRunAdmin(admin.ModelAdmin):
    """Read-only: runs are a record of what happened."""

    list_display = ["created_at", "architecture", "question", "answered", "route", "duration_ms", "reasoner"]
    list_filter = ["architecture", "answered", "reasoner"]
    search_fields = ["question", "answer"]

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False
