import json
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from apps.core.errors import DomainError
from apps.knowledge.models import Collection
from apps.knowledge.services import ingest_file


class Command(BaseCommand):
    help = "Add files to a collection, which is created when it does not exist."

    def add_arguments(self, parser):
        parser.add_argument("files", nargs="+", type=Path)
        parser.add_argument("--collection", default="demo")
        parser.add_argument(
            "--metadata", type=json.loads, default={}, help='JSON, for example {"domain": "legal"}'
        )

    def handle(self, *args, files, collection, metadata, **options):
        target, _ = Collection.objects.get_or_create(
            slug=collection, defaults={"name": collection.capitalize()}
        )
        for path in files:
            try:
                document, created = ingest_file(target, path, metadata=metadata)
            except (DomainError, OSError) as exc:
                raise CommandError(f"{path}: {exc}") from exc
            self.stdout.write(
                f"{'added' if created else 'exists'}  {document.title} ({document.chunks.count()} passages)"
            )
