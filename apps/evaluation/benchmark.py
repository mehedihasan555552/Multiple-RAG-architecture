"""Which architecture suits which question? Every architecture answers the same 48 questions."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import median

from apps.rag.architectures import ARCHITECTURES
from apps.rag.engine import answer_question
from apps.reasoning import encoders

from .questions import KINDS, SPLITS


@dataclass(frozen=True)
class Outcome:
    architecture: str
    kind: str
    question: str
    answer: str
    problems: list[str]
    duration_ms: int


def run_benchmark(
    architectures: Sequence[str], split: str, progress: Callable[[str], None] = lambda text: None
) -> list[Outcome]:
    outcomes = []
    for slug in architectures:
        encoders.relevance_model().forget()  # or later architectures would profit from earlier ones
        for kind, checks in SPLITS[split].items():
            for check in checks:
                run = answer_question(slug, check.question, record=False)
                outcomes.append(
                    Outcome(slug, kind, check.question, run.answer, check.problems(run), run.duration_ms)
                )
        progress(slug)
    return outcomes


def summarise(outcomes: Sequence[Outcome]) -> dict:
    """Solved questions per architecture and kind, the overall share and the median duration."""
    table = {}
    for slug in dict.fromkeys(o.architecture for o in outcomes):
        own = [o for o in outcomes if o.architecture == slug]
        solved = {kind: sum(not o.problems for o in own if o.kind == kind) for kind in KINDS}
        table[slug] = {
            "name": ARCHITECTURES[slug].name,
            "solved": solved,
            "total": sum(solved.values()),
            "median_ms": round(median(o.duration_ms for o in own)),
        }
    return {"kinds": KINDS, "architectures": table}
