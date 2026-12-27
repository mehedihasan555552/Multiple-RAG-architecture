from django.core.management import call_command
from django.core.management.base import BaseCommand

from apps.knowledge import demo
from apps.reasoning import encoders


class Command(BaseCommand):
    help = "Create both databases and load the sample documents and business data. Safe to run again."

    def handle(self, *args, **options):
        call_command("migrate", verbosity=0)
        call_command("migrate", database="analytics", verbosity=0)
        self.stdout.write("Loading the local models. The first time, this downloads about 290 MB.")
        encoders.relevance_model()  # not needed yet, but better now than during the first question
        collection = demo.load_documents(self.stdout.write)
        rows = demo.load_analytics()
        self.stdout.write(
            self.style.SUCCESS(
                f'Collection "{collection.slug}": {collection.documents.count()} documents, '
                f"{collection.entities.count()} graph entities. Business database: {rows} rows."
            )
        )
