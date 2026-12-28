"""Long reports, written section by section.

A small model cannot write ten pages in one go: it repeats itself, loses the thread and drifts from the figures. So a report is an
OUTLINE that code owns (this catalog), and the model writes one section at a time from that section's own figures: a few hundred words each,
in full, detailed sentences. Code then checks every number in the section against those figures (verify.ungrounded) and assembles the
document, with the figure tables added from the tool results.

This module is the shared part: the catalog of report types and their sections, the figures worked out in code for each section
(`derived`), the prompt the model is given (`section_prompt`: the same text trains the model and serves it) and the check a written
section must pass (`check_section`).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .verify import ungrounded


REPORT_ROLE = ("You write one section of a long management report at a time, in formal British English, in detailed paragraphs. "
               "You use only the figures you are given and never invent one. The instructions for the section come in the message.")


@dataclass(frozen=True)
class Section:
    id: str
    heading: str
    brief: str  # what the section must cover
    tools: tuple[str, ...]  # the tools whose results are its figures
    words: tuple[int, int] = (260, 420)  # the length asked for


@dataclass(frozen=True)
class Report:
    id: str
    title: str
    agent: str  # the module agent that owns it (for the system prompt)
    asks: re.Pattern
    sections: tuple[Section, ...] = field(default_factory=tuple)


def S(id, heading, brief, tools, words=(260, 420)):
    return Section(id, heading, brief, tuple(tools), words)


_SUMMARY = S("summary", "Executive summary", "Open with the overall position in plain terms: what the figures say about the health of the business, the two or three things that matter most, and the main action. Write it last in the reader's mind: it must stand alone.", (), (220, 340))
_RECS = S("recommendations", "Recommendations and way forward", "Turn the findings into prioritised actions: what to do first, who should own it, what to measure and when to look again. Say what each action is meant to change.", (), (280, 440))


def _r(id, title, agent, asks, *sections):
    return Report(id, title, agent, re.compile(asks, re.I), tuple(sections))


REPORTS: tuple[Report, ...] = (
    _r("cfo", "CFO Report", "accounts", r"\b(cfo|chief financial|financial review|financial report)\b",
       _SUMMARY,
       S("performance", "Financial performance", "Explain income, expenses and net result for the period: how large each is, what share of income the costs take, whether the business made a profit or a loss and by how much, and what the margin says about pricing and cost control.", ("accounts__profit_and_loss",)),
       S("trend", "Month-by-month trend", "Walk through the months: the strongest and weakest, any months with no sales, the direction of travel, and what the pattern suggests about seasonality or dependence on a few large sales.", ("accounts__monthly_trend",)),
       S("position", "Financial position", "Describe what the business owns and owes: assets against liabilities, the equity left, and what the proportions say about solvency and how much the business relies on borrowed or unpaid money.", ("accounts__balance_sheet",)),
       S("cash", "Cash and liquidity", "Say how much cash and bank money there is, how it is spread across accounts, and whether it is enough to meet what is owed in the short term.", ("accounts__cash_position", "accounts__aging")),
       S("receivables", "Receivables and collections", "Cover who owes the business money, how much, how overdue it is and how concentrated it is in a few customers. Explain the risk to cash and what collection action is sensible.", ("accounts__aging", "accounts__top_parties")),
       S("payables", "Payables and supplier exposure", "Cover what the business owes suppliers, the largest creditors, how overdue the bills are and the risk to supply or relationships if payment is late.", ("accounts__aging", "accounts__top_parties")),
       S("tax", "Tax position", "Explain the tax owed or recoverable from the tax summary, what it implies for the cash needed, and any compliance point the figures raise.", ("accounts__tax_summary",), (200, 340)),
       S("risks", "Risks and observations", "List and explain the main financial risks the figures show (concentration, liquidity, overdue balances, thin margin). For each, say why it matters and what would reduce it. State possible causes as things to check, not as facts.", ("accounts__profit_and_loss", "accounts__aging")),
       _RECS),
    _r("financial_performance", "Financial Performance Report", "accounts", r"\b(profit and loss|p\s*&\s*l|performance report|income statement|profitability)\b",
       _SUMMARY,
       S("income", "Income", "Describe total income, its main sources and what they show about where the money comes from.", ("accounts__profit_and_loss", "accounts__top_parties")),
       S("expenses", "Expenses", "Describe total expenses, the largest cost lines and what share of income they take. Say which costs look controllable.", ("accounts__profit_and_loss",)),
       S("result", "Net result and margin", "Explain the net profit or loss, the margin and what it means for the owners and for the ability to reinvest.", ("accounts__profit_and_loss",)),
       S("trend", "Trend over the period", "Describe how income and results moved month by month and what the movement suggests.", ("accounts__monthly_trend",)),
       _RECS),
    _r("balance_sheet", "Balance Sheet Review", "accounts", r"\b(balance sheet|financial position|statement of financial position)\b",
       _SUMMARY,
       S("assets", "Assets", "Describe what the business owns, in total and in its main groups, and how liquid those assets are.", ("accounts__balance_sheet", "accounts__cash_position")),
       S("liabilities", "Liabilities", "Describe what the business owes, to whom and how soon, and how large it is next to the assets.", ("accounts__balance_sheet", "accounts__aging")),
       S("equity", "Equity and solvency", "Explain the equity, the ratio of assets to liabilities, and what they say about the strength of the business.", ("accounts__balance_sheet",)),
       _RECS),
    _r("cash_flow", "Cash Position and Liquidity Report", "accounts", r"\b(cash flow|cash position report|liquidity)\b",
       _SUMMARY,
       S("cash", "Cash on hand", "Describe the cash and bank balances account by account and what they allow the business to do.", ("accounts__cash_position",)),
       S("inflows", "Expected inflows", "Explain what customers owe, how overdue it is and how much of it can reasonably be expected soon.", ("accounts__aging",)),
       S("outflows", "Expected outflows", "Explain what is owed to suppliers and when it falls due, and the pressure it puts on cash.", ("accounts__aging", "accounts__tax_summary")),
       S("outlook", "Liquidity outlook", "Put inflows and outflows together: can the business meet its obligations, where is the gap, and what to do about it.", ("accounts__cash_position", "accounts__aging")),
       _RECS),
    _r("accounts", "Accounts Report", "accounts", r"\b(accounts? report|accounting report|bookkeeping report|books report|ledger report)\b",
       _SUMMARY,
       S("balance", "State of the books", "Say whether the books balance, the totals of debits and credits and what the trial balance shows about the accounts.", ("accounts__trial_balance",)),
       S("position", "Assets, liabilities and equity", "Summarise the balance sheet and explain each of its three parts.", ("accounts__balance_sheet",)),
       S("result", "Results for the period", "Summarise income, expenses and the net result.", ("accounts__profit_and_loss",)),
       S("receivables", "Customer balances", "Summarise who owes the business and how overdue it is.", ("accounts__aging",)),
       S("payables", "Supplier balances", "Summarise what the business owes suppliers.", ("accounts__aging",)),
       S("tax", "Tax", "Summarise the tax position.", ("accounts__tax_summary",), (180, 300)),
       _RECS),
    _r("receivables", "Receivables and Debtors Report", "accounts", r"\b(receivables?|debtors?|collections?|who owes us)\b.*\b(report|analysis|review)\b|\b(debtors?|receivables?) (report|analysis|review)\b",
       _SUMMARY,
       S("overview", "Overview of what is owed", "State the total owed, how much is overdue and how old the oldest balance is.", ("accounts__aging",)),
       S("concentration", "Largest debtors", "Name the largest debtors, the share each holds and the risk of depending on a few.", ("accounts__aging", "accounts__top_parties")),
       S("risk", "Collection risk", "Explain which balances are at risk and why, as possibilities to check.", ("accounts__aging",)),
       S("actions", "Collection plan", "Give a practical, ordered collection plan with owners and follow-up dates.", ("accounts__aging",)),
       _RECS),
    _r("payables", "Payables and Creditors Report", "accounts", r"\b(payables?|creditors?|supplier (balances|bills))\b.*\b(report|analysis|review)\b|\b(creditors?|payables?) (report|analysis|review)\b",
       _SUMMARY,
       S("overview", "Overview of what is owed", "State the total owed to suppliers, how much is overdue and how old the oldest bill is.", ("accounts__aging",)),
       S("concentration", "Largest creditors", "Name the largest creditors and the share of the total each holds.", ("accounts__aging", "accounts__top_parties")),
       S("risk", "Supply and relationship risk", "Explain the risk to supply and to terms if bills are paid late.", ("accounts__aging",)),
       S("actions", "Payment plan", "Give a practical, ordered plan for paying what is due, with the cash it needs.", ("accounts__aging", "accounts__cash_position")),
       _RECS),
    _r("sales", "Sales Performance Report", "selling", r"\b(sales (report|performance|review|analysis)|selling report)\b",
       _SUMMARY,
       S("totals", "Sales performance", "Describe the sales total for the period and what it says about demand.", ("selling__sales_summary",)),
       S("customers", "Customers", "Describe the customers who bring the most revenue and how dependent the business is on them.", ("accounts__top_parties", "selling__list_customers")),
       S("pipeline", "Quotations and orders", "Describe the quotations and orders by status: how many are open, how many are won or lost, and what is likely to convert.", ("selling__quotations_by_status", "selling__orders_by_status")),
       S("open", "Open orders", "Describe the orders still to be delivered and what delaying them risks.", ("selling__open_orders", "selling__recent_sales_orders")),
       _RECS),
    _r("procurement", "Procurement and Purchasing Report", "buying", r"\b(procurement|purchasing|purchases?|buying) (report|review|analysis)\b",
       _SUMMARY,
       S("orders", "Purchase orders", "Describe purchase orders by status and what is waiting to be received or billed.", ("buying__purchase_orders_by_status", "buying__open_purchase_orders")),
       S("suppliers", "Suppliers and spend", "Describe where the money goes: the largest suppliers and the share of spend each holds.", ("accounts__top_parties", "buying__list_suppliers")),
       S("exposure", "Commitments and exposure", "Explain what the business has committed to buy and how it compares with cash.", ("buying__open_purchase_orders", "accounts__cash_position")),
       _RECS),
    _r("inventory", "Inventory and Stock Report", "stock", r"\b(inventory|stock) (report|review|analysis|valuation)\b",
       _SUMMARY,
       S("value", "Stock value", "Describe the value of stock by warehouse and what it ties up in cash.", ("stock__stock_value_by_warehouse",)),
       S("items", "Items that matter most", "Describe the items holding the most value and the risk of that concentration.", ("stock__top_items_by_value", "stock__list_items")),
       S("exceptions", "Exceptions", "Describe negative stock or other irregularities, why they matter and how to correct them.", ("stock__negative_stock",)),
       _RECS),
    _r("hr", "HR and Payroll Report", "hr", r"\b(hr|human resources?|payroll|staff|workforce|headcount) (report|review|analysis|summary)\b",
       _SUMMARY,
       S("headcount", "Headcount", "Describe the number of staff by department and what the spread says about the organisation.", ("hr__headcount_by_department",)),
       S("attendance", "Attendance", "Describe attendance, absence and what it means for productivity.", ("hr__attendance_summary",)),
       S("payroll", "Payroll cost", "Describe payroll by month, how it is moving and its weight in the cost of the business.", ("hr__payroll_by_month",)),
       _RECS),
    _r("projects", "Project Status Report", "projects", r"\b(project (status|progress)? ?(report|review)|projects? report)\b",
       _SUMMARY,
       S("status", "Projects by status", "Describe how many projects are in each status and what the mix says about delivery.", ("projects__projects_by_status",)),
       S("overdue", "Overdue work", "Describe the overdue tasks, which projects they sit in and the consequence of the delay.", ("projects__overdue_tasks",)),
       _RECS),
    _r("crm", "Sales Pipeline Report", "crm", r"\b(crm|pipeline|leads?|opportunit\w+) (report|review|analysis)\b",
       _SUMMARY,
       S("funnel", "Lead funnel", "Describe the leads by stage, where they drop out and what it says about the sales process.", ("crm__lead_funnel",)),
       S("opportunities", "Opportunities", "Describe the opportunities by status and the value at stake.", ("crm__opportunities_by_status",)),
       _RECS),
    _r("assets", "Fixed Assets Report", "assets", r"\b(fixed )?assets? (report|review|register|summary)\b",
       _SUMMARY,
       S("summary", "Asset register", "Describe the assets held, their total value and their condition in terms of age and depreciation.", ("assets__asset_summary",)),
       S("categories", "Assets by category", "Describe the assets by category and where most of the value sits.", ("assets__assets_by_category",)),
       _RECS),
    _r("manufacturing", "Production Report", "manufacturing", r"\b(production|manufacturing|work orders?) (report|review|status)\b",
       _SUMMARY,
       S("work_orders", "Work orders", "Describe the work orders by status and what is behind schedule.", ("manufacturing__work_orders_by_status",)),
       S("boms", "Bills of materials", "Describe the active bills of materials and what they say about the products being made.", ("manufacturing__active_boms",)),
       _RECS),
    _r("tax", "Tax Compliance Report", "accounts", r"\b(tax|vat) (report|compliance|review|position)\b",
       _SUMMARY,
       S("position", "Tax position", "Explain the tax charged, the tax paid or recoverable and the net amount due.", ("accounts__tax_summary",)),
       S("cash", "Cash needed", "Relate the tax due to the cash available and say whether it can be met.", ("accounts__tax_summary", "accounts__cash_position")),
       _RECS),
    _r("board", "Board and Management Report", "accounts", r"\b(board|management|executive|annual|quarterly|monthly) (report|pack|presentation|summary)\b",
       _SUMMARY,
       S("results", "Results", "Summarise income, expenses and the net result, and how they compare with what the business can bear.", ("accounts__profit_and_loss", "accounts__monthly_trend")),
       S("position", "Position and liquidity", "Summarise assets, liabilities, equity and cash.", ("accounts__balance_sheet", "accounts__cash_position")),
       S("customers", "Customers and receivables", "Summarise sales performance, key customers and what is owed.", ("accounts__top_parties", "accounts__aging")),
       S("operations", "Operations", "Summarise stock, purchasing and projects as far as the figures show.", ("stock__stock_value_by_warehouse", "buying__open_purchase_orders", "projects__projects_by_status")),
       S("risks", "Risks", "List and explain the main risks the figures show, as possibilities to check.", ("accounts__aging", "accounts__profit_and_loss")),
       _RECS),
)
BY_ID = {r.id: r for r in REPORTS}
REPORT_WORDS = re.compile(r"\b(report|analysis|review|summary|presentation|pack|write[- ]?up|document|memo)\b", re.I)


def detect(task: str) -> Report | None:
    """The report type a request asks for, or None. A request must use a report word and match one type's pattern."""
    if not task or not REPORT_WORDS.search(task):
        return None
    for r in REPORTS:
        if r.asks.search(task):
            return r
    return None


# --------------------------------------------------------------------------- figures worked out in code


def _amounts(rows) -> list[float]:
    out = []
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, dict):
            for k in ("amount", "balance", "outstanding", "total", "value"):
                if isinstance(r.get(k), (int, float)):
                    out.append(float(r[k]))
                    break
    return out


def _pct(a: float, b: float) -> str:
    return f"{a * 100 / b:.1f}%" if b else ""


def derived(result: dict) -> list[str]:
    """Plain statements with figures computed from one tool result (shares, ratios, gaps), so the model is handed the arithmetic."""
    out: list[str] = []
    cur = result.get("currency", "")
    if all(isinstance(result.get(k), (int, float)) for k in ("income", "expenses")) and result["income"]:
        out.append(f"Expenses are {_pct(result['expenses'], result['income'])} of income.")
        if "net_profit" in result:
            out.append(f"The net {'profit' if result['net_profit'] >= 0 else 'loss'} is {cur} {abs(result['net_profit']):,.0f}.")
    if all(isinstance(result.get(k), (int, float)) for k in ("assets", "liabilities")) and result["liabilities"]:
        out.append(f"Assets are {result['assets'] / result['liabilities']:.2f} times liabilities.")
        if result.get("assets"):
            out.append(f"Liabilities are {_pct(result['liabilities'], result['assets'])} of assets.")
    for key in ("parties", "rows", "accounts", "invoices"):
        amounts = sorted(_amounts(result.get(key)), reverse=True)
        total = result.get("total_outstanding") or result.get("total") or sum(amounts)
        if len(amounts) >= 2 and total:
            out.append(f"The largest of the {len(amounts)} listed {key} holds {_pct(amounts[0], total)} of the total; the top two hold {_pct(sum(amounts[:2]), total)}.")
            break
    if isinstance(result.get("oldest_days_overdue"), (int, float)):
        out.append(f"The oldest balance is {result['oldest_days_overdue']:.0f} days overdue.")
    return out


# --------------------------------------------------------------------------- the prompt, shared by teaching and serving


def section_prompt(report: Report, section: Section, company: str, period: str, results: dict[str, dict]) -> str:
    """The user message the model is given to write one section. `results` is {tool name: its result}."""
    lo, hi = section.words
    facts = json.dumps(results, ensure_ascii=False, indent=1) if results else "(no figures: write from the other sections' findings)"
    calc = [s for r in results.values() for s in derived(r)]
    parts = [
        f'Write the section "{section.heading}" of the {report.title} for {company}, {period}.',
        f"What it must cover: {section.brief}",
        f"Length: {lo} to {hi} words, in several paragraphs of full, detailed sentences in a formal management-report tone. "
        "Explain what each figure means for the business, compare figures with one another, and say what the reader should do about it.",
        "Rules: use ONLY the figures below; every number you write must appear below or be a sum, difference or percentage of them. "
        "State causes as possibilities to check, never as facts. Do not write the section heading, a title or bullet lists.",
        "FIGURES:\n" + facts,
    ]
    if calc:
        parts.append("WORKED OUT:\n" + "\n".join("- " + c for c in calc))
    return "\n\n".join(parts)


def evidence(results: dict[str, dict]) -> list[str]:
    return [json.dumps(results, ensure_ascii=False)] + [s for r in results.values() for s in derived(r)]


# --------------------------------------------------------------------------- the check a written section must pass

BAD_PHRASES = re.compile(r"\b(as an ai|language model|i cannot|i don't have|\[insert|lorem ipsum|placeholder)\b", re.I)


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text))


def check_section(text: str, section: Section, results: dict[str, dict]) -> list[str]:
    """The problems with a written section (empty when it is good): too short, a heading or list, a repeated sentence, an invented figure."""
    problems = []
    n = words(text)
    lo, hi = section.words
    if n < lo * 0.8:
        problems.append(f"too short ({n} words, wanted {lo}+)")
    if n > hi * 1.5:
        problems.append(f"too long ({n} words)")
    if re.search(r"^\s*(#|[-*•]\s|\d+\.\s)", text, re.M):
        problems.append("has a heading or a list")
    if BAD_PHRASES.search(text):
        problems.append("contains an AI disclaimer or a placeholder")
    sentences = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 30]
    if len(sentences) != len(set(sentences)):
        problems.append("repeats a sentence")
    bad = ungrounded(text, evidence(results))
    if bad:
        problems.append("figures not in the data: " + ", ".join(bad))
    return problems
