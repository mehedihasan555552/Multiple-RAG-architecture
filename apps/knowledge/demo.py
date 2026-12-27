"""Loads the bundled sample data: 31 files in every supported format and the business database."""

import csv
import json
from collections.abc import Callable
from pathlib import Path

from django.conf import settings
from django.db import transaction

from apps.analytics.models import PurchaseOrder, QuarterlyResult, Supplier, SupportTicket

from .models import Collection
from .services import ingest_file

SAMPLE_DATA = Path(settings.BASE_DIR) / "sample_data"


def load_documents(report: Callable[[str], None] = lambda message: None) -> Collection:
    manifest = json.loads((SAMPLE_DATA / "manifest.json").read_text())
    details = manifest["collection"]
    collection, _ = Collection.objects.get_or_create(slug=details["slug"], defaults=details)
    for entry in manifest["documents"]:
        document, created = ingest_file(
            collection, SAMPLE_DATA / entry["file"], title=entry.get("title", ""), metadata=entry["metadata"]
        )
        report(f"{'added' if created else 'exists'}  {document.title} ({document.chunks.count()} passages)")
    return collection


def load_analytics() -> int:
    """Replace the business data with the sample. Returns the number of rows."""

    def rows(name: str) -> list[dict]:
        with (SAMPLE_DATA / "analytics" / f"{name}.csv").open(newline="") as file:
            # Empty cells are missing values, for example an order that was not delivered yet.
            return [{k: v or None for k, v in row.items()} for row in csv.DictReader(file)]

    with transaction.atomic(using="analytics"):
        for model in (PurchaseOrder, Supplier, QuarterlyResult, SupportTicket):
            model.objects.all().delete()
        suppliers = {
            s.name: s for s in Supplier.objects.bulk_create(Supplier(**row) for row in rows("suppliers"))
        }
        orders = [
            PurchaseOrder(**row | {"supplier": suppliers[row["supplier"]]}) for row in rows("purchase_orders")
        ]
        PurchaseOrder.objects.bulk_create(orders)
        results = QuarterlyResult.objects.bulk_create(
            QuarterlyResult(**row) for row in rows("quarterly_results")
        )
        tickets = SupportTicket.objects.bulk_create(SupportTicket(**row) for row in rows("support_tickets"))
    return len(suppliers) + len(orders) + len(results) + len(tickets)
