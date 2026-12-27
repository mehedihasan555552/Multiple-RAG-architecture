"""Every use case of every architecture, end to end, on the bundled documents."""

import pytest

from apps.evaluation.use_cases import USE_CASES
from apps.rag.architectures import ARCHITECTURES
from apps.rag.engine import answer_question

CHECKS = [
    pytest.param(case.architecture, check, id=f"{case.architecture}-{case.name}-{number}")
    for case in USE_CASES
    for number, check in enumerate(case.checks, start=1)
]


def test_every_use_case_of_every_architecture_has_a_check():
    promised = {(a.slug, name) for a in ARCHITECTURES.values() for name in a.use_cases}
    checked = {(case.architecture, case.name) for case in USE_CASES}
    assert promised == checked
    assert len(ARCHITECTURES) == 9
    assert len(checked) == 31


@pytest.mark.django_db(databases=["default", "analytics"])
@pytest.mark.parametrize(("architecture", "check"), CHECKS)
def test_use_case(architecture, check):
    run = answer_question(architecture, check.question)
    assert not check.problems(run), f"{check.question}\n-> {run.answer}"
