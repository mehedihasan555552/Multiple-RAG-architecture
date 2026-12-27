"""A small business database that the SQL retriever can query. Table names are short so that SQL stays readable."""

from django.db import models


class Supplier(models.Model):
    name = models.CharField(max_length=120, unique=True)
    country = models.CharField(max_length=60)
    category = models.CharField(max_length=60, help_text="What the supplier delivers")

    class Meta:
        db_table = "supplier"
        ordering = ["name"]

    def __str__(self) -> str:
        return self.name


class PurchaseOrder(models.Model):
    supplier = models.ForeignKey(Supplier, on_delete=models.CASCADE, related_name="orders")
    item = models.CharField(max_length=120)
    quantity = models.PositiveIntegerField()
    amount_usd = models.PositiveIntegerField(help_text="Order value in US dollars")
    ordered_on = models.DateField()
    due_on = models.DateField()
    delivered_on = models.DateField(null=True, blank=True, help_text="Late when after due_on")

    class Meta:
        db_table = "purchase_order"
        ordering = ["ordered_on"]

    def __str__(self) -> str:
        return f"{self.item} from {self.supplier}"


class QuarterlyResult(models.Model):
    segment = models.CharField(max_length=60, help_text="Pumps or Services")
    period_start = models.DateField(help_text="First day of the quarter")
    year = models.PositiveSmallIntegerField()
    quarter = models.PositiveSmallIntegerField()
    revenue_musd = models.DecimalField(
        max_digits=8, decimal_places=1, help_text="Revenue in millions of US dollars"
    )

    class Meta:
        db_table = "quarterly_result"
        ordering = ["year", "quarter", "segment"]

    def __str__(self) -> str:
        return f"{self.segment} Q{self.quarter} {self.year}"


class SupportTicket(models.Model):
    product = models.CharField(max_length=60)
    category = models.CharField(max_length=60)
    opened_on = models.DateField()
    resolved_on = models.DateField(null=True, blank=True)

    class Meta:
        db_table = "support_ticket"
        ordering = ["opened_on"]

    def __str__(self) -> str:
        return f"{self.category} ({self.product})"
