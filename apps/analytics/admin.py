from django.contrib import admin

from .models import PurchaseOrder, QuarterlyResult, Supplier, SupportTicket


@admin.register(Supplier)
class SupplierAdmin(admin.ModelAdmin):
    list_display = ["name", "country", "category"]


@admin.register(PurchaseOrder)
class PurchaseOrderAdmin(admin.ModelAdmin):
    list_display = ["supplier", "item", "amount_usd", "due_on", "delivered_on"]
    list_filter = ["supplier"]
    list_select_related = ["supplier"]


@admin.register(QuarterlyResult)
class QuarterlyResultAdmin(admin.ModelAdmin):
    list_display = ["segment", "year", "quarter", "revenue_musd"]
    list_filter = ["year", "segment"]


@admin.register(SupportTicket)
class SupportTicketAdmin(admin.ModelAdmin):
    list_display = ["product", "category", "opened_on", "resolved_on"]
    list_filter = ["category", "product"]
