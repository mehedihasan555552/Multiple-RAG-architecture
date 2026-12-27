from django.core.management.base import BaseCommand

from apps.knowledge.models import Collection
from apps.knowledge.services import rebuild_vector_index


class Command(BaseCommand):
    help = "Rebuild the vector index of every collection from the database, for example after changing the embedding model."

    def handle(self, *args, **options):
        for collection in Collection.objects.all():
            self.stdout.write(f"{collection.slug}: {rebuild_vector_index(collection)} passages")
