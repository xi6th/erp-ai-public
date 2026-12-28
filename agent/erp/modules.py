"""One specialist per ERPNext module: its id, label, routing words and the role text its model reads.

The specialists have no tool code here. Their tools (the reports, the ledger statements) live on the ERP site and
reach the model through agent/remote.py: the site sends a catalog with each question and runs the tools itself,
against its own database, as the person asking. This service holds no database login.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

from ..tool import ToolError

# The period names the site's `sales_summary` tool accepts; fast.py words a plain "sales this month" without a model turn.
PERIODS = ("today", "this_month", "last_month", "this_quarter", "this_year", "last_30_days")


def period_dates(name: str, today: date) -> tuple[date, date]:
    """(start, end) for a named period, ends included; a ToolError for an unknown name."""
    if name == "today":
        return today, today
    if name == "this_month":
        return today.replace(day=1), today
    if name == "last_month":
        end = today.replace(day=1) - timedelta(days=1)
        return end.replace(day=1), end
    if name == "this_quarter":
        return date(today.year, 3 * ((today.month - 1) // 3) + 1, 1), today
    if name == "this_year":
        return date(today.year, 1, 1), today
    if name == "last_30_days":
        return today - timedelta(days=29), today
    raise ToolError("'period' must be one of: " + ", ".join(PERIODS) + ".")


# --------------------------------------------------------------------------- module specs

_STAY = "Use only your tools; never guess or compute a figure yourself. Quote the company, currency and dates the tool returned. If a tool says there is no data, say so plainly and give no figure. You cannot submit, change or delete records; the create_* tools only save drafts, so say a created record is a draft the user must review and submit. If the request is outside your area, say so briefly."


@dataclass(frozen=True)
class ModuleSpec:
    id: str
    label: str
    feature: str  # a few words, shown in the guide's ask_* description
    keywords: dict[str, int]  # phrase -> weight (multi-word phrases weigh more); matched as whole words, plurals allowed
    role: str
    overview: tuple[tuple[str, dict], ...] = field(default=())  # no-model default calls: (site tool name, fixed args)


MODULES: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        "accounts", "Accounts", "ledger, statements, cash, receivables and payables",
        {"profit": 2, "loss": 1, "p&l": 3, "balance sheet": 3, "trial balance": 3, "cash": 2, "bank": 2, "receivable": 3, "payable": 3,
         "debtor": 3, "creditor": 3, "aging": 3, "ageing": 3, "overdue": 1, "invoice": 2, "revenue": 2, "expense": 2, "ledger": 3, "journal": 2,
         "income": 1, "margin": 2, "owe": 2, "owed": 2, "top customer": 3, "top supplier": 3, "financial": 2, "finance": 2, "money": 1,
         "company": 3, "companies": 3, "create invoice": 4, "make invoice": 4, "raise invoice": 4, "payment": 3, "paid": 1, "received": 1, "tax": 3, "vat": 3, "chart of accounts": 3, "account": 1,
         "general ledger": 3, "statement": 2, "trend": 2, "monthly": 2, "fiscal year": 2, "cost center": 3},
        "Accounts, the finance agent: profit and loss, balance sheet, trial balance, cash, receivables and payables ageing, "
        "top customers/suppliers, invoice lookup and one invoice in full (invoice_detail), the chart of accounts (list_accounts), any "
        "account's balance (account_balance), income or expense by account (account_breakdown), the general ledger, journal entries, "
        "payments received or made (find_payments), one customer's or supplier's statement (party_statement), the monthly trend, "
        "tax owed (tax_summary), fiscal years and cost centers. To create: create_sales_invoice, create_purchase_invoice, create_payment "
        "(against a submitted invoice). Call list_companies first if the company is unclear. " + _STAY,
        (("profit_and_loss", {}), ("cash_position", {}), ("aging", {"kind": "receivable"})),
    ),
    ModuleSpec(
        "selling", "Selling", "quotations, sales orders and what is still to deliver",
        {"quotation": 3, "quote": 2, "sales order": 3, "sell": 1, "selling": 2, "sold": 1, "sales": 1, "turnover": 2, "delivery": 1, "customer": 1,
         "open order": 3, "to deliver": 2, "pipeline": 1},
        "Selling, the sales agent: sales invoiced in a period (sales_summary: call it first for any 'sales' question, with no "
        "arguments for this month), quotations and sales orders by status, open orders still to deliver or bill, and to create a sales order (create_sales_order) or add a customer (create_customer). " + _STAY,
        (("sales_summary", {}), ("quotations_by_status", {}), ("orders_by_status", {})),
    ),
    ModuleSpec(
        "buying", "Buying", "purchase orders and what is still to receive",
        {"purchase order": 3, "supplier": 1, "vendor": 2, "procurement": 3, "buying": 3, "purchase": 2, "to receive": 2, "rfq": 3},
        "Buying, the purchasing agent: purchase orders by status, open orders still to receive or bill, and to create a purchase order (create_purchase_order) or add a supplier (create_supplier). " + _STAY,
        (("purchase_orders_by_status", {}),),
    ),
    ModuleSpec(
        "stock", "Stock", "inventory, warehouses and item values",
        {"stock": 3, "inventory": 3, "warehouse": 3, "item": 1, "sku": 2, "reorder": 2, "valuation": 2, "on hand": 2, "negative stock": 3},
        "Stock, the inventory agent: stock value per warehouse, the items holding most value, negative-stock errors, and to add an item (create_item). " + _STAY,
        (("stock_value_by_warehouse", {}),),
    ),
    ModuleSpec(
        "hr", "HR", "employees, attendance and payroll totals",
        {"employee": 3, "staff": 2, "headcount": 3, "attendance": 3, "payroll": 3, "salary": 2, "salaries": 2, "department": 2, "hire": 1, "leave": 2, "absent": 2},
        "HR, the people agent: headcount by department, attendance, and payroll totals by month (never an individual's pay). " + _STAY,
        (("headcount_by_department", {}), ("attendance_summary", {})),
    ),
    ModuleSpec(
        "projects", "Projects", "projects and tasks",
        {"project": 3, "task": 3, "milestone": 2, "deadline": 2, "timesheet": 2, "overdue task": 3, "behind schedule": 2},
        "Projects, the project agent: projects by status and open tasks past their due date. " + _STAY,
        (("projects_by_status", {}), ("overdue_tasks", {})),
    ),
    ModuleSpec(
        "crm", "CRM", "leads and opportunities",
        {"lead": 3, "opportunity": 3, "opportunities": 3, "prospect": 2, "funnel": 3, "crm": 3, "campaign": 1, "conversion": 2},
        "CRM, the pipeline agent: lead funnel by status and opportunities by status and amount. " + _STAY,
        (("lead_funnel", {}), ("opportunities_by_status", {})),
    ),
    ModuleSpec(
        "assets", "Assets", "fixed assets and depreciation",
        {"asset": 3, "depreciation": 3, "fixed asset": 3, "book value": 3, "equipment": 1},
        "Assets, the fixed-asset agent: assets by status and category with gross cost and book value. " + _STAY,
        (("asset_summary", {}),),
    ),
    ModuleSpec(
        "manufacturing", "Manufacturing", "work orders and bills of materials",
        {"work order": 3, "bom": 3, "bill of materials": 3, "production": 2, "manufacture": 3, "manufacturing": 3, "produced": 1},
        "Manufacturing, the production agent: work orders by status and which items have active BOMs. " + _STAY,
        (("work_orders_by_status", {}),),
    ),
    ModuleSpec(
        "schema", "Data dictionary", "which DocTypes and fields the ERP has",
        # Weighted above the module words that appear in the same questions ("fields of a Sales Invoice": invoice weighs 2 for accounts).
        {"doctype": 8, "field": 6, "which field": 8, "what field": 8, "custom field": 8, "column": 4, "schema": 6, "data dictionary": 8, "table name": 6,
         "database table": 8, "record type": 4, "stored": 12},
        "Data dictionary, the schema agent: which DocTypes (record types, each with a database table named tab plus the DocType) and fields the ERP has. "
        "list_doctypes finds DocTypes by name or module; describe_doctype lists one DocType's fields (field name, label, type, whether required, what a Link or Select points to), "
        "and with search narrows to one field; find_field finds which DocTypes have a field by its name or label. Quote DocType names, field names and labels exactly as the tool "
        "returned them; never guess or invent one. You read metadata only, never records, and you cannot change anything. If the request is about the data itself "
        "(figures, invoices, customers), say another agent answers it.",
    ),
)


def module_by_id(mid: str) -> ModuleSpec | None:
    return next((m for m in MODULES if m.id == mid), None)
