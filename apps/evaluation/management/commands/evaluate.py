import json
from dataclasses import asdict
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.evaluation.benchmark import run_benchmark, summarise
from apps.evaluation.questions import KINDS, SPLITS
from apps.evaluation.use_cases import USE_CASES
from apps.knowledge.models import Collection
from apps.rag.architectures import ARCHITECTURES
from apps.rag.engine import answer_question
from apps.reasoning import get_reasoner


class Command(BaseCommand):
    help = "Check all use cases, then compare the architectures on 48 questions of eight kinds."

    def add_arguments(self, parser):
        parser.add_argument(
            "--architectures", nargs="+", choices=list(ARCHITECTURES), default=list(ARCHITECTURES)
        )
        parser.add_argument(
            "--split", choices=list(SPLITS), default="test", help="Set of benchmark questions"
        )
        parser.add_argument("--save", type=Path, metavar="FILE", help="Write the results as JSON")

    def handle(self, *args, architectures, split, save, **options):
        if not Collection.objects.filter(slug="demo").exists():
            raise CommandError("The questions are about the sample data. Run manage.py seed_demo first.")
        # The first question would otherwise pay for loading the models.
        answer_question("advanced", "warm up", record=False)
        self.stdout.write(f"Reasoner: {get_reasoner().name}\n")
        use_cases = self._use_cases(architectures)
        outcomes = run_benchmark(
            architectures, split, lambda slug: self.stdout.write(f"  {ARCHITECTURES[slug].name} finished")
        )
        summary = summarise(outcomes)
        self._table(summary)
        if save:
            path = Path(settings.BASE_DIR) / save
            path.parent.mkdir(parents=True, exist_ok=True)
            content = {
                "reasoner": get_reasoner().name,
                "split": split,
                **summary,
                "use_cases": use_cases,
                "outcomes": [asdict(o) for o in outcomes],
            }
            path.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")
            self.stdout.write(f"\nSaved to {save}")

    def _use_cases(self, architectures) -> list[dict]:
        results = []
        for case in USE_CASES:
            if case.architecture not in architectures:
                continue
            problems = [
                p
                for check in case.checks
                for p in check.problems(answer_question(case.architecture, check.question, record=False))
            ]
            mark = self.style.ERROR("fail") if problems else self.style.SUCCESS("pass")
            self.stdout.write(
                f"  {mark}  {ARCHITECTURES[case.architecture].name}: {case.name} {'; '.join(problems)}"
            )
            results.append(
                {
                    "architecture": case.architecture,
                    "name": case.name,
                    "checks": len(case.checks),
                    "passed": not problems,
                }
            )
        passed = sum(r["passed"] for r in results)
        self.stdout.write(f"\nUse cases passed: {passed} of {len(results)}\n")
        return results

    def _table(self, summary: dict) -> None:
        self.stdout.write("\nQuestions solved, by kind")
        self.stdout.write(
            f"{'':<16}" + "".join(f"{kind[:11]:>13}" for kind in KINDS) + f"{'total':>9}{'median':>9}"
        )
        for row in summary["architectures"].values():
            cells = "".join(f"{f'{row["solved"][kind]}/6':>13}" for kind in KINDS)
            self.stdout.write(f"{row['name']:<16}{cells}{row['total']:>6}/48{row['median_ms']:>6} ms")
