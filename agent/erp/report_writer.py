"""Writes a long report (agent/erp/reports.py) section by section: code runs the tools and owns the outline, the model writes one section at a time.

For each section: the tools named in the outline are run (once each, results shared between sections), the model is given that section's prompt
(`reports.section_prompt`, the same text it was trained on) and nothing else, and what it writes is checked in code (`reports.check_section`: long
enough, no headings or lists, no repeated sentence, every number backed by the figures). A section that fails is retried with the problems named;
one that still fails is NOT shown: the section then carries its figures only, with a plain note. Code adds the tables from the tool results and
assembles the document, so nothing in it is a figure the ledger did not return.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Callable

from ..types import TurnResult
from . import reports as rp
from .analysis import _period
from .modules import period_dates
from .render import chart_slot, render

Call = Callable[[str, dict], tuple[bool, str]]
Turn = Callable[[list, list, "Callable[[str], None] | None"], TurnResult]
Progress = Callable[[str], None]
RETRIES = 2

_FROM_TO = {"accounts__profit_and_loss", "accounts__top_parties", "accounts__monthly_trend", "accounts__tax_summary", "selling__quotations_by_status",
            "selling__orders_by_status", "buying__purchase_orders_by_status", "hr__attendance_summary", "hr__payroll_by_month", "crm__lead_funnel",
            "crm__opportunities_by_status", "manufacturing__work_orders_by_status", "selling__sales_summary"}
_AS_OF = {"accounts__balance_sheet", "accounts__cash_position", "accounts__aging"}
_LIMIT = {"selling__open_orders", "selling__recent_sales_orders", "buying__open_purchase_orders", "stock__stock_value_by_warehouse", "stock__top_items_by_value",
          "stock__negative_stock", "hr__headcount_by_department", "projects__overdue_tasks", "assets__assets_by_category", "manufacturing__active_boms"}
_SEARCH = {"selling__list_customers", "buying__list_suppliers", "stock__list_items"}
_THINK = re.compile(r"<think>.*?</think>", re.S)


def tool_args(tool: str, section_id: str, company: str, start: date, end: date, period: str) -> dict:
    """The arguments a section's tool is run with."""
    args: dict = {}
    if tool in _SEARCH:
        return {"limit": 15}
    args["company"] = company
    if tool in _FROM_TO:
        args.update(from_date=str(start), to_date=str(end))
        if tool == "selling__sales_summary":
            args = {"company": company, "period": period}
    if tool in _AS_OF:
        args["as_of"] = str(end)
    if tool in _LIMIT:
        args["limit"] = 15
    if tool == "accounts__aging":
        args["kind"] = "payable" if section_id in ("payables", "suppliers", "outflows") else "receivable"
    if tool == "accounts__top_parties":
        args["party"] = "supplier" if section_id in ("payables", "suppliers") else "customer"
    return args


def _system(today: date) -> str:
    """The system prompt the model was trained with (header, role, date). Where tool_calling.py is not installed the serving layer's
    prompt compaction supplies the header from the 'Your role:' paragraph."""
    try:
        from tool_calling import _compose
        return _compose(rp.REPORT_ROLE, str(today))
    except ImportError:
        return f"Your role: {rp.REPORT_ROLE}\n\nToday is {today}."


def clean(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def _write_section(turn: Turn, system: str, prompt: str, section: rp.Section, results: dict) -> tuple[str | None, list[str]]:
    """(text, []) for a section that passes the check, else (None, the problems of the last attempt)."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    problems: list[str] = []
    for _ in range(RETRIES + 1):
        got = turn(messages, [], None)
        if got.status != 200:
            return None, [f"the model could not answer (status {got.status})"]
        text = clean(got.content)
        problems = rp.check_section(text, section, results)
        if not problems:
            return text, []
        messages = [*messages, {"role": "assistant", "content": text},
                    {"role": "user", "content": "Rewrite the whole section and fix these problems: " + "; ".join(problems) + ". Same rules as before."}]
    return None, problems


def _tables(results: dict[str, dict]) -> str:
    out = []
    for tool, result in results.items():
        shown = render(tool, json.dumps(result))
        if shown:
            out.append(shown + "\n\n" + chart_slot(tool))
    return "\n\n".join(out)


def write_report(task: str, call: Call, turn: Turn, today: date | None = None, on_progress: Progress | None = None,
                 on_section: Callable[[str], None] | None = None) -> tuple[str, str] | None:
    """(agent id, the report as markdown) when `task` asks for a report type in the catalog, else None.
    on_progress("Writing: Cash and liquidity (4 of 10)") says where it is; on_section gets each finished section as it is done."""
    report = rp.detect(task)
    if report is None:
        return None
    today = today or date.today()
    period = _period(task)
    start, end = period_dates(period, today)
    ok, text = call("accounts__list_companies", {})
    if not ok:
        return None
    names = [c["name"] for c in json.loads(text)]
    named = [n for n in names if n.lower() in task.lower()]
    company = (named or names or [""])[0]
    if not company:
        return report.agent, "There is no company in the ERP yet, so there is nothing to report on."
    cache: dict[str, dict] = {}

    def figures(tool: str, section_id: str) -> dict | None:
        key = f"{tool}|{section_id if tool in ('accounts__aging', 'accounts__top_parties') else ''}"
        if key not in cache:
            ok, body = call(tool, tool_args(tool, section_id, company, start, end, period))
            try:
                cache[key] = json.loads(body) if ok else None
            except ValueError:
                cache[key] = None
        return cache[key]

    all_tools = list(dict.fromkeys(t for s in report.sections for t in s.tools))
    system = _system(today)
    pieces = [f"# {report.title}: {company}", f"*{period.replace('_', ' ').capitalize()} ({start} to {end}). Prepared {today}. Every figure comes from the ERP; the commentary is checked against those figures.*"]
    contents = ["**Contents**"] + [f"{i}. {s.heading}" for i, s in enumerate(report.sections, 1)]
    pieces.append("\n".join(contents))
    skipped: list[str] = []
    for i, section in enumerate(report.sections, 1):
        if on_progress:
            on_progress(f"Writing: {section.heading} ({i} of {len(report.sections)})")
        results = {}
        for tool in (section.tools or all_tools[:4]):
            got = figures(tool, section.id)
            if got is not None:
                results[tool] = got
        body = f"## {i}. {section.heading}"
        if not results:
            piece = body + "\n\nThe ERP returned no figures for this section."
            skipped.append(section.heading)
        else:
            narrative, problems = _write_section(turn, system, rp.section_prompt(report, section, company, period.replace("_", " "), results), section, results)
            if narrative is None:
                skipped.append(section.heading)
                narrative = "*The commentary for this section could not be verified against the figures, so it is left out. The figures follow.*"
            piece = body + "\n\n" + narrative
            if section.tools:  # the summary and recommendations restate others' figures: no table of their own
                tables = _tables(results)
                if tables:
                    piece += "\n\n" + tables
        pieces.append(piece)
        if on_section:
            on_section(piece)
    if skipped:
        pieces.append("**Note:** the commentary was left out of: " + ", ".join(skipped) + ".")
    return report.agent, "\n\n".join(pieces)
