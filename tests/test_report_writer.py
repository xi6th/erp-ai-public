"""agent/erp/report_writer.py: the outline is code's, each section is written by the model and checked, a failing section is never shown."""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.erp import reports as rp  # noqa: E402
from agent.erp.report_writer import write_report  # noqa: E402
from agent.types import TurnResult  # noqa: E402

PNL = {"company": "Acme", "currency": "NGN", "from": "2026-01-01", "to": "2026-12-09", "income": [{"account": "Sales", "amount": 5000000}],
       "expenses": [{"account": "Rent", "amount": 1200000}], "total_income": 5000000, "total_expenses": 1200000, "net_profit": 3800000}


def call(name, args):
    if name == "accounts__list_companies":
        return True, json.dumps([{"name": "Acme", "currency": "NGN"}])
    if name == "accounts__profit_and_loss":
        return True, json.dumps(PNL)
    return True, json.dumps({"company": "Acme", "currency": "NGN", "note": "no matching records"})


GOOD = " ".join(f"Sentence {i} explains how total income of 5,000,000 compares with expenses of 1,200,000 and why the board should care about the gap." for i in range(1, 17))


def test_a_request_that_is_not_a_report_is_left_alone():
    assert write_report("what is our profit", call, lambda *a: TurnResult(200, GOOD)) is None


def test_it_writes_each_section_checks_it_and_assembles_the_document():
    seen = []
    agent, text = write_report("write a CFO report for this year", call, lambda m, t, d: seen.append(m) or TurnResult(200, GOOD), today=date(2026, 12, 9))
    assert agent == "accounts" and text.startswith("# CFO Report: Acme")
    for i, s in enumerate(rp.BY_ID["cfo"].sections, 1):
        assert f"## {i}. {s.heading}" in text
    assert seen and seen[0][1]["content"].startswith('Write the section')


def test_a_section_that_invents_a_figure_is_never_shown():
    bad = GOOD + " Income grew by 9,876,543 over the period."
    agent, text = write_report("cfo report", call, lambda m, t, d: TurnResult(200, bad), today=date(2026, 12, 9))
    assert "9,876,543" not in text
    assert "could not be verified" in text and "left out" in text


def test_a_retry_names_the_problems_and_can_succeed():
    answers = iter(["Too short.", GOOD] + [GOOD] * 100)
    asked = []

    def turn(m, t, d):
        asked.append(m)
        return TurnResult(200, next(answers))

    _, text = write_report("cfo report", call, turn, today=date(2026, 12, 9))
    assert any("Rewrite the whole section" in x[-1]["content"] for x in asked)
    assert "could not be verified" not in text.split("## 2.")[0]


def test_a_model_error_leaves_the_figures_without_commentary():
    _, text = write_report("cfo report", call, lambda m, t, d: TurnResult(500, ""), today=date(2026, 12, 9))
    assert "## 2." in text and "could not be verified" in text
