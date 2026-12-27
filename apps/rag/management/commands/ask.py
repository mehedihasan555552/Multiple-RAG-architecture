from django.core.management.base import BaseCommand, CommandError

from apps.core.errors import DomainError
from apps.rag.architectures import ARCHITECTURES
from apps.rag.engine import stream_answer
from apps.rag.models import QueryRun


class Command(BaseCommand):
    help = 'Ask one question and watch the steps: manage.py ask adaptive "Who does Priya Raman report to?"'

    def add_arguments(self, parser):
        parser.add_argument("architecture", choices=list(ARCHITECTURES))
        parser.add_argument("question")
        parser.add_argument("--collection", default="demo")

    def handle(self, *args, architecture, question, collection, **options):
        try:
            for item in stream_answer(architecture, question, collection=collection):
                if isinstance(item, QueryRun):
                    self._print(item)
                else:
                    self.stdout.write(self.style.HTTP_INFO(f"  {item['step']:<16}") + item["summary"])
        except DomainError as exc:
            raise CommandError(str(exc)) from exc

    def _print(self, run: QueryRun) -> None:
        self.stdout.write(
            f"\n{self.style.SUCCESS(run.answer) if run.answered else self.style.WARNING(run.answer)}\n"
        )
        for c in run.citations:
            place = f", page {c['page']}" if "page" in c else ""
            section = f" > {c['section']}" if c["section"] else ""
            self.stdout.write(f"  [{c['number']}] {c['title']}{section}{place}")
        self.stdout.write(f"\n{run.duration_ms} ms, reasoner: {run.reasoner}")
