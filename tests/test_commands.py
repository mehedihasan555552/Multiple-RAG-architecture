import json
from io import StringIO

import pytest
from django.core.management import CommandError, call_command

from apps.evaluation.questions import KINDS, SPLITS
from apps.evaluation.use_cases import USE_CASES
from apps.knowledge.models import Document
from apps.rag.models import QueryRun

pytestmark = pytest.mark.django_db(databases=["default", "analytics"])


def run(*args, **options):
    out = StringIO()
    call_command(*args, stdout=out, no_color=True, **options)
    return out.getvalue()


def test_seeding_twice_changes_nothing():
    before = set(Document.objects.values_list("pk", "checksum"))
    assert "31 documents" in run("seed_demo")
    assert set(Document.objects.values_list("pk", "checksum")) == before


def test_ask_prints_steps_answer_and_sources():
    output = run("ask", "adaptive", "Who does Priya Raman report to?")
    assert "Route: graph" in output
    assert "Tomas Lindqvist" in output
    assert "[1] Knowledge graph" in output


def test_ask_reports_an_unknown_collection():
    with pytest.raises(CommandError, match="no collection"):
        run("ask", "naive", "Hello", collection="missing")


def test_ingest_and_reindex(tmp_path):
    note, tool = tmp_path / "note.md", tmp_path / "tool.exe"
    note.write_text("# Note\n\nThe meeting is on Tuesday.\n")
    tool.write_text("x")
    assert "added  Note (1 passages)" in run(
        "ingest", str(note), collection="notes", metadata={"domain": "hr"}
    )
    assert "exists" in run("ingest", str(note), collection="notes")
    assert "notes: 1 passages" in run("reindex")
    with pytest.raises(CommandError, match="not supported"):
        run("ingest", str(tool), collection="notes")


def test_evaluate_reports_and_saves_without_recording_runs(tmp_path):
    target = tmp_path / "results.json"
    output = run("evaluate", "--architectures", "graph", "--split", "development", "--save", str(target))
    assert "Use cases passed: 4 of 4" in output
    results = json.loads(target.read_text())
    assert results["architectures"]["graph"]["solved"]["Relationships"] == 6
    assert len(results["outcomes"]) == 48
    assert not QueryRun.objects.exists()


def test_benchmark_sets_are_balanced_and_do_not_overlap():
    asked = {
        name: {c.question for checks in split.values() for c in checks} for name, split in SPLITS.items()
    }
    assert all([len(split[kind]) for kind in KINDS] == [6] * 8 for split in SPLITS.values())
    assert not asked["test"] & asked["development"]
    assert not (asked["test"] | asked["development"]) & {
        c.question for case in USE_CASES for c in case.checks
    }
