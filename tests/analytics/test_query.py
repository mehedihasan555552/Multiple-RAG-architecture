import time

import pytest
from django.db import DatabaseError

from apps.analytics import query
from apps.analytics.models import Supplier
from apps.analytics.query import UnsafeQueryError, check_select, query_passages, run_select

pytestmark = pytest.mark.django_db(databases=["default", "analytics"])


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM supplier",
        "INSERT INTO supplier SELECT * FROM supplier",
        "SELECT 1; DROP TABLE supplier",
        "WITH gone AS (DELETE FROM supplier RETURNING id) SELECT * FROM gone",
        "SELECT * FROM auth_user",
        "SELECT name FROM sqlite_master",
        "SELECT * FROM main.supplier",
        "SELECT * FROM (SELECT * FROM auth_user) AS u",
        "SELECT name FROM supplier UNION SELECT password FROM auth_user",
        "SELECT load_extension('x')",
        "PRAGMA table_info(supplier)",
        "ATTACH DATABASE 'other' AS o",
        "not sql at all (",
        "",
    ],
)
def test_anything_but_a_plain_read_is_refused(sql):
    with pytest.raises(UnsafeQueryError):
        check_select(sql)


@pytest.mark.parametrize(
    ("sql", "limit"),
    [
        ("SELECT name FROM supplier", 20),
        ("SELECT name FROM supplier LIMIT 5", 5),
        ("SELECT name FROM supplier LIMIT 100000", 20),
        ("WITH s AS (SELECT id FROM supplier) SELECT COUNT(*) AS n FROM s", 20),
    ],
)
def test_reads_get_a_row_limit(sql, limit):
    assert check_select(sql).endswith(f"LIMIT {limit}")


def test_connection_is_read_only_even_without_the_parser():
    with pytest.raises(DatabaseError, match="readonly"):
        run_select("DELETE FROM supplier")
    assert Supplier.objects.count() == 4


def test_runaway_query_is_interrupted(monkeypatch):
    monkeypatch.setattr(query, "MAX_SECONDS", 0.3)
    started = time.monotonic()
    with pytest.raises(DatabaseError, match="interrupted"):
        run_select("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c")
    assert time.monotonic() - started < 3


def test_rows_become_a_citable_passage():
    [passage] = query_passages("SELECT name AS supplier, country FROM supplier WHERE name LIKE 'Nord%'")
    assert passage.page_content == "supplier: Nordwind Components, country: Norway."
    assert "LIKE" in passage.metadata["sql"]
    assert query_passages("SELECT name FROM supplier WHERE name = 'Nobody'") == []


def test_vetted_metrics_pass_their_own_guard_and_run():
    for metric in query.METRICS:
        assert query_passages(metric.sql), metric.name


def test_period_in_the_question_limits_the_query(reasoner):
    whole = reasoner.write_sql("Which supplier delivered late most often?", query.catalog())
    quarter = reasoner.write_sql("Which supplier delivered late most often in Q3 2025?", query.catalog())
    assert "2025" not in whole
    assert "'2025-07-01'" in quarter
    assert "'2025-10-01'" in quarter
    assert reasoner.write_sql("How do I reset the pump controller?", query.catalog()) is None
