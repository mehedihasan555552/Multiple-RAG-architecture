from django.db import models


class QueryRun(models.Model):
    """One answered question with its evidence and every step that led there."""

    architecture = models.CharField(max_length=20)
    collection = models.SlugField()
    question = models.TextField()
    answer = models.TextField()
    answered = models.BooleanField(help_text="False when the system declined for lack of evidence")
    route = models.CharField(max_length=20, blank=True, help_text="Strategy chosen by Adaptive RAG")
    citations = models.JSONField(default=list)
    trace = models.JSONField(default=list)
    reasoner = models.CharField(max_length=100)
    duration_ms = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-id"]
        indexes = [models.Index(fields=["architecture", "-created_at"], name="run_architecture_recent")]

    def __str__(self) -> str:
        return f"{self.architecture}: {self.question[:60]}"
