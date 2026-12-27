"""Running SQL that a language model wrote.

Three independent safeguards: the statement is parsed and must be a single SELECT over known
tables; the connection is switched to read-only; and rows and run time are limited.
"""

import re
import time

import sqlglot
from django.apps import apps
from django.db import DatabaseError, connections
from langchain_core.documents import Document as Passage
from sqlglot import exp

from apps.core.errors import DomainError
from apps.reasoning.base import Metric, SqlCatalog

ALIAS = "analytics"
MAX_ROWS = 20
MAX_SECONDS = 5


class UnsafeQueryError(DomainError):
    """The statement is not a plain read of the analytics tables, or the database rejected it."""


def _tables() -> dict[str, type]:
    return {model._meta.db_table: model for model in apps.get_app_config(ALIAS).get_models()}


def describe_schema() -> str:
    """The tables and columns as text for a prompt, generated from the Django models."""
    lines = []
    for table, model in _tables().items():
        columns = []
        for field in model._meta.concrete_fields:
            target = f" references {field.related_model._meta.db_table}(id)" if field.is_relation else ""
            note = f" -- {field.help_text}" if field.help_text else ""
            columns.append(f"  {field.column} {field.db_type(connections[ALIAS])}{target}{note}")
        lines.append(f"{table}\n" + "\n".join(columns))
    return "\n\n".join(lines)


def check_select(sql: str) -> str:
    """Return the statement with a row limit, or raise UnsafeQueryError."""
    try:
        statements = sqlglot.parse(sql, dialect="sqlite")
    except sqlglot.errors.SqlglotError as exc:
        raise UnsafeQueryError("The generated SQL cannot be parsed.") from exc
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        raise UnsafeQueryError("Only a single SELECT statement is allowed.")
    query = statements[0]
    if query.find(exp.DML, exp.DDL, exp.Command, exp.Into):
        raise UnsafeQueryError("Only a single SELECT statement is allowed.")
    # Functions that sqlglot does not know could be anything, including ones that read files.
    if unknown := query.find(exp.Anonymous):
        raise UnsafeQueryError(f"The function {unknown.name} is not allowed.")
    defined_here = {cte.alias_or_name for cte in query.find_all(exp.CTE)}
    for table in query.find_all(exp.Table):
        if table.db or table.name not in _tables().keys() | defined_here:
            raise UnsafeQueryError(f"The table {table.sql()} is not available.")
    limit = query.args.get("limit")
    if limit is None or not limit.expression.is_int or int(limit.expression.this) > MAX_ROWS:
        query = query.limit(MAX_ROWS)
    return query.sql(dialect="sqlite")


def run_select(sql: str) -> tuple[list[str], list[tuple]]:
    """Run a checked statement on its own read-only connection. Safe to call from any thread."""
    connection = connections.create_connection(ALIAS)
    try:
        with connection.cursor() as cursor:
            cursor.execute("PRAGMA query_only = ON")
            deadline = time.monotonic() + MAX_SECONDS
            connection.connection.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
            cursor.execute(sql)
            return [column[0] for column in cursor.description], cursor.fetchmany(MAX_ROWS)
    finally:
        connection.close()


def query_passages(sql: str) -> list[Passage]:
    """Run SQL and return the rows as one passage that can be read and cited like any other."""
    checked = check_select(sql)
    try:
        columns, rows = run_select(checked)
    except DatabaseError as exc:
        raise UnsafeQueryError(f"The database reported: {exc}.") from exc
    if not rows:
        return []
    names = [column.replace("_", " ") for column in columns]
    text = "; ".join(", ".join(f"{n}: {v}" for n, v in zip(names, row, strict=True)) for row in rows)
    years = set(re.findall(r"'(20\d{2})-\d{2}-\d{2}'", checked)[:1])
    return [
        Passage(
            f"{text}.",
            metadata={
                "title": "Business database",
                "section": ", ".join(names),
                "sql": checked,
                "atomic": True,
                "retriever": "sql",
                "modality": "table",
                **({"year": int(years.pop())} if years else {}),
            },
        )
    ]


METRICS = [
    Metric(
        name="Late deliveries by supplier",
        examples=[
            "Which supplier delivered late most often?",
            "How many late deliveries did a supplier have?",
            "How many late deliveries were there per supplier?",
        ],
        sql="""
            SELECT s.name AS supplier, COUNT(*) AS late_deliveries
            FROM purchase_order AS o JOIN supplier AS s ON s.id = o.supplier_id
            WHERE o.delivered_on > o.due_on
            GROUP BY s.name ORDER BY late_deliveries DESC, supplier""",
        date_column="o.due_on",
    ),
    Metric(
        name="Spend by supplier",
        examples=[
            "How much did we spend with a supplier?",
            "What is the total order value per supplier?",
            "Which supplier do we buy the most from?",
        ],
        sql="""
            SELECT s.name AS supplier, SUM(o.amount_usd) AS total_spend_usd
            FROM purchase_order AS o JOIN supplier AS s ON s.id = o.supplier_id
            GROUP BY s.name ORDER BY total_spend_usd DESC""",
        date_column="o.ordered_on",
    ),
    Metric(
        name="Revenue per year",
        examples=["What was the total revenue in a year?", "How much revenue did the company make?"],
        sql="""
            SELECT year, SUM(revenue_musd) AS revenue_million_usd
            FROM quarterly_result GROUP BY year ORDER BY year""",
        date_column="period_start",
    ),
    Metric(
        name="Revenue by segment",
        examples=[
            "How much revenue did the services segment make?",
            "What was the revenue of the pumps segment?",
            "How is revenue split between the segments?",
        ],
        sql="""
            SELECT segment, SUM(revenue_musd) AS revenue_million_usd
            FROM quarterly_result GROUP BY segment ORDER BY revenue_million_usd DESC""",
        date_column="period_start",
    ),
    Metric(
        name="Support tickets by category",
        examples=[
            "How many support tickets were there per category?",
            "What do customers open the most support tickets about?",
            "What is the most common reason for a support ticket?",
        ],
        sql="""
            SELECT category, COUNT(*) AS support_tickets
            FROM support_ticket GROUP BY category ORDER BY support_tickets DESC, category""",
        date_column="opened_on",
    ),
]


def catalog() -> SqlCatalog:
    return SqlCatalog(db_schema=describe_schema(), metrics=METRICS)
