"""Running an agent turn: pick the agent, build its prompt and tools, run the loop (the original app's `internal/ai/host.go` + api layer).

`agent="auto"` (or "concierge") is the guide, which asks the specialists. A specialist id runs that agent
directly. Specialists answer the guide through their own short loop, one level deep: they have no ask_* tools.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable

from .host import Host, Outcome, Toolbox
from .loop import LoopOptions, LoopResult, Step, run_loop
from .profile import active_profile
from .prompts import system_prompt
from .services import (
    CONCIERGE_ID,
    CONCIERGE_LABEL,
    Service,
    concierge_host,
    concierge_role,
    service_by_id,
    services,
    specialist_host,
)
from .tools import Context, MemoryStore, registry
from .types import Msg, TurnFunc

SPECIALIST_MAX_STEPS = 10
SPECIALIST_MAX_CALLS = 20


@dataclass
class Callbacks:
    on_agent: Callable[[str], None] | None = None  # who is answering now (a handoff)
    on_delta: Callable[[str], None] | None = None
    on_working: Callable[[str], None] | None = None
    on_step: Callable[[Step], None] | None = None
    on_discard: Callable[[], None] | None = None
    should_stop: Callable[[], bool] | None = None


@dataclass
class AgentResult:
    agent: str
    result: LoopResult
    trail: list[str] = field(default_factory=list)  # the specialists the guide asked, in order


def _with_dictionary(request: str, module_id: str) -> str:
    """The request plus the exact DocType and field names it mentions (agent/erp/dictionary.py): the module agents
    consult the data dictionary in-process, with no model turn. ERP profile only."""
    if active_profile() != "erp":
        return request
    from .erp.dictionary import with_notes

    return with_notes(request, module_id)


def _history_with_dictionary(history: list[Msg], module_id: str) -> list[Msg]:
    """`history` with the dictionary notes on the last user message (the earlier turns are left as they were)."""
    for i in range(len(history) - 1, -1, -1):
        m = history[i]
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            noted = _with_dictionary(m["content"], module_id)
            return history if noted == m["content"] else [*history[:i], {**m, "content": noted}, *history[i + 1:]]
    return history


def _offer(host: Host, task: str) -> Host:
    """The specialist's tools narrowed to the ones the request fits (agent/erp/select.py): fewer tool definitions for the model to read before it
    answers. The full set stays callable. ERP profile only, and off unless AGENT_SELECT=1: llama.cpp reuses its cached prompt prefix when the tool list is the same on every request, and a list that changes per request measured slower (8.1 s vs 5.7 s median) at the same accuracy."""
    if active_profile() != "erp" or os.environ.get("AGENT_SELECT", "0") != "1":
        return host
    from .erp.select import select_tools

    return Host(defs=select_tools(host.defs, task), index=host.index, describe=host.describe)


def _finalizer(task: str):
    """What ends a specialist's run early: the tool results worded in code (agent/erp/render.py). ERP profile only; None keeps the model-worded answer."""
    if active_profile() != "erp" or os.environ.get("AGENT_RENDER", "1") == "0":
        return None
    from .erp.render import finalize

    return lambda calls: finalize(calls, task)


def _commentator(task: str, turn):
    """ERP profile only: a few conversational sentences above a code-worded answer (agent/erp/commentary.py). AGENT_COMMENTARY=0 turns it off."""
    if active_profile() != "erp" or os.environ.get("AGENT_COMMENTARY", "1") == "0":
        return None
    from .erp.commentary import WRITES, commentary

    def run(table: str, calls: list[tuple[str, bool, str]]) -> str | None:
        if any(WRITES.search(name) for name, _, _ in calls):
            return None  # a created draft is worded exactly, with its link
        return commentary(turn, task, table, [text for _, ok, text in calls if ok])

    return run


def _checked(reply: str, evidence: list[tuple[str, str]], task: str) -> str:
    """A model-written answer, checked against the tool results it came from (agent/erp/verify.py). A figure no result supports means the model
    mixed things up: the results are shown as tables instead (written in code), or, when they cannot be, the answer carries a warning."""
    if active_profile() != "erp" or not reply or not evidence or os.environ.get("AGENT_VERIFY", "1") == "0":
        return reply
    from .erp.render import render
    from .erp.verify import ungrounded

    bad = ungrounded(reply, [text for _, text in evidence], task)
    if not bad:
        return reply
    shown = [out for name, text in evidence[-3:] if (out := render(name, text))]
    if shown:
        return "\n\n".join(shown)
    return reply + "\n\n*Check these against the ERP: " + ", ".join(bad) + " could not be matched to the data the tools returned.*"


ACCESS_QUESTION = re.compile(r"^\W*(which|what)\b.*\b(do|can|may) (i|we) (have )?(access|see|view)\b|\bwhat can (i|we) (access|see)\b", re.I)


def _access_follow_up(task: str, history: list[dict]) -> str:
    """"Which do I have access to?" straight after a list of companies means the companies: placed by keyword, not left to the guide to guess."""
    if not ACCESS_QUESTION.search(task):
        return task
    earlier = [m["content"] for m in history[:-1] if m.get("role") == "assistant" and isinstance(m.get("content"), str)]
    if earlier and re.search(r"compan(y|ies)", earlier[-1], re.I):
        return "Which companies are in the system?"
    return task


def agent_ids() -> list[str]:
    return [CONCIERGE_ID, *(s.id for s in services())]


def preroute_enabled() -> bool:
    """ERP profile only: place the task by keyword before the guide model sees it (AGENT_PREROUTE=0 turns it off)."""
    return active_profile() == "erp" and os.environ.get("AGENT_PREROUTE", "1") != "0"


def agent_label(agent_id: str) -> str:
    svc = service_by_id(agent_id)
    return svc.label if svc else CONCIERGE_LABEL


def build_toolbox(ctx: Context | None = None) -> Toolbox:
    return Toolbox(registry(ctx))


def _provenance(tools: list[str]) -> str:
    """One line under a code-worded answer: which of the site's tools were read for it, and when (the figures are never saved from an earlier answer)."""
    from datetime import datetime, timezone

    names = [t.split("__", 1)[-1].replace("_", " ") for t in tools if not t.endswith("list_companies")]
    if not names:
        return ""
    return f"\n\n_Read live from your ERP at {datetime.now(timezone.utc):%H:%M} UTC: {', '.join(names)}._"



_ASKED = re.compile(r"\b(provide|more (details|information)|need(s)? (more|the following)|which one|choose from|I still need|Send the missing or corrected details)\b", re.I)
_ANSWER = re.compile(r"\b[A-Za-z][A-Za-z ]{1,20}\s*[:=]\s*\S")  # "Customer: alex" - a reply that fills in fields
_CREATING = re.compile(r"\b(create|make|raise|issue|draw up|add)\b.*\b(invoice|bill|quotation|order|entry|payment)\b|\b(invoice|bill|quotation|order|entry|payment)\b.*\b(create|make|raise)\b", re.I | re.S)


from .erp.document_flow import is_create_request  # noqa: E402
from .erp.update_flow import edits_lines, is_update_request  # noqa: E402


_CONTINUE = re.compile(r"^\W*(?:ok(?:ay)?\W+|please\W+|so\W+)?(?:continue|carry on|go on|go ahead|proceed|resume|finish|keep going|complete)\b[^\n]{0,80}$", re.I)


def pending_request(history: list[Msg]) -> str | None:
    """A reply such as "Customer: alex, Company: Example" answers the agent's question about a record being created.
    Placed on its own by keyword it goes to the wrong agent and the original request is lost, so the request and the replies travel together.
    Walks back to the create request that the agent asked questions about, as long as nothing was saved since.
    Returns that request plus the replies, or None when the last message is not such an answer."""
    texts = [(m.get("role"), m.get("content")) for m in history if isinstance(m.get("content"), str) and m.get("role") in ("user", "assistant")]
    resuming = len(texts) >= 3 and texts[-1][0] == "user" and bool(_CONTINUE.match(texts[-1][1]))  # "continue with the invoice": the questions are still open
    if len(texts) < 3 or texts[-1][0] != "user" or len(texts[-1][1]) > 600 or not (resuming or _ANSWER.search(texts[-1][1])):
        return None
    replies: list[str] = []
    for i in range(len(texts) - 1, -1, -1):
        role, text = texts[i]
        if role == "assistant":
            if re.search(r"\b(draft|saved|created)\b.*\b(ACC-|SINV|PINV|SO-|PO-)", text, re.I | re.S) or re.match(r"I (?:saved|updated) \*\*", text):
                return None  # that record was made: a new topic
            continue
        if (_CREATING.search(text) or is_create_request(text) or is_update_request(text) or edits_lines(text)) and i + 1 < len(texts) and any(_ASKED.search(t) for r, t in texts[i + 1:] if r == "assistant"):
            if not replies:
                return text if resuming else None
            return f"{text}\n\nDetails you asked for:\n" + "\n".join(reversed(replies))
        if i < len(texts) - 1 and len(text) > 600:
            return None
        if not (resuming and i == len(texts) - 1):
            replies.append(text)
        if len(replies) > 4:
            return None
    return None


def run_agent(
    turn: TurnFunc,
    history: list[Msg],
    agent: str = "auto",
    toolbox: Toolbox | None = None,
    ctx: Context | None = None,
    read_only: bool = False,
    max_steps: int | None = None,
    max_calls: int | None = None,
    cb: Callbacks | None = None,
    today: str | None = None,
    memories: list[str] | None = None,
) -> AgentResult:
    """Run one turn of the conversation `history` (user/assistant messages) and return the answer.

    `memories`: what the calling site remembers (it keeps the memory itself); None = read this service's own file."""
    ctx = ctx or Context.default()
    toolbox = toolbox or build_toolbox(ctx)
    cb = cb or Callbacks()
    memories = memories if memories is not None else MemoryStore(ctx).lines()
    trail: list[str] = []
    rendered: set[str] = set()  # the specialists whose answer was written in code from a tool result
    agent = CONCIERGE_ID if agent in ("auto", "", None) else agent

    def run_specialist(svc: Service, request: str) -> Outcome:
        trail.append(svc.id)
        if cb.on_agent:
            cb.on_agent(svc.id)
        host = _offer(specialist_host(toolbox, svc, read_only), request)
        inner = run_loop(
            turn,
            LoopOptions(
                system=system_prompt(svc.role, memories, read_only, today),
                history=[{"role": "user", "content": _with_dictionary(request, svc.id)}],
                host=host,
                max_steps=SPECIALIST_MAX_STEPS,
                max_calls=SPECIALIST_MAX_CALLS,
                on_working=cb.on_working,
                should_stop=cb.should_stop,
                finalize=_finalizer(request),
                commentary=_commentator(request, turn),
            ),
        )
        if cb.on_agent:
            cb.on_agent(CONCIERGE_ID)
        if inner.error:
            return Outcome(False, f"{svc.label} could not answer ({inner.error}{': ' + inner.detail if inner.detail else ''}).")
        if inner.rendered:
            rendered.add(svc.id)
        return Outcome(True, _checked(inner.reply, [] if inner.rendered else inner.evidence, request) or f"{svc.label} had nothing to report.")

    def _quick_answer(task: str) -> AgentResult | None:
        """A plain sales / profit-and-loss question: the tool already holds the answer, so word it in code."""
        from .erp.fast import fast_answer

        hosts: dict[str, Host] = {}
        read_live: list[str] = []  # the tools actually called for this answer, shown under it so nobody has to wonder whether it is a saved reply

        def call(name: str, args: dict) -> tuple[bool, str]:
            svc = service_by_id(name.split("__")[0])
            host = hosts.setdefault(svc.id, specialist_host(toolbox, svc, read_only))
            if cb.on_working:
                cb.on_working({"accounts": "Reading the ledger", "schema": "Reading the data dictionary"}.get(svc.id, "Reading sales"))
            out = host.call_tool(name, args)
            if out.ok and name not in read_live:
                read_live.append(name)
            return out.ok, out.text

        try:
            got = fast_answer(task, call)
        except Exception:  # noqa: BLE001 - any trouble: let the model-driven specialist handle it
            return None
        if got is None:
            return None
        agent_id, reply = got
        reply += _provenance(read_live)
        trail.append(agent_id)
        step = Step(f"{service_by_id(agent_id).label} answered", ok=True)
        if cb.on_agent:
            cb.on_agent(agent_id)
        if cb.on_step:
            cb.on_step(step)
        if cb.on_delta:
            cb.on_delta(reply)
        return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=[step]), trail)

    def _long_report(task: str) -> AgentResult | None:
        """A request for a CFO, accounts, sales... report: written section by section (agent/erp/report_writer.py), each section checked in code."""
        from .erp.report_writer import write_report

        hosts: dict[str, Host] = {}

        def call(name: str, args: dict) -> tuple[bool, str]:
            svc = service_by_id(name.split("__")[0])
            host = hosts.setdefault(svc.id, specialist_host(toolbox, svc, read_only))
            out = host.call_tool(name, args)
            return out.ok, out.text

        def progress(text: str) -> None:
            if cb.on_working:
                cb.on_working(text)

        try:
            got = write_report(task, call, turn, today=date.fromisoformat(today) if today else None, on_progress=progress)
        except Exception:  # noqa: BLE001 - any trouble: the specialists answer as before
            return None
        if got is None:
            return None
        agent_id, reply = got
        trail.append(agent_id)
        step = Step(f"{service_by_id(agent_id).label} wrote the report", ok=True)
        if cb.on_agent:
            cb.on_agent(agent_id)
        if cb.on_step:
            cb.on_step(step)
        if cb.on_delta:
            cb.on_delta(reply)
        return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=[step]), trail)

    def _ranked_list(task: str) -> AgentResult | None:
        """"The last 5 sales invoices": the model reads what is asked, the site's list_documents fetches it (agent/erp/understand.py)."""
        from .erp.understand import ranked_list

        def call(name: str, args: dict) -> tuple[bool, str]:
            svc = service_by_id(name.split("__")[0])
            out = specialist_host(toolbox, svc, read_only).call_tool(name, args)
            return out.ok, out.text

        try:
            reply = ranked_list(task, turn, call)
        except Exception:  # noqa: BLE001 - any trouble: the normal routing answers
            return None
        if reply is None:
            return None
        trail.append("schema")
        step = Step(f"{service_by_id('schema').label} listed the records", ok=True)
        if cb.on_agent:
            cb.on_agent("schema")
        if cb.on_step:
            cb.on_step(step)
        if cb.on_delta:
            cb.on_delta(reply)
        return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=[step]), trail)

    def _create_document(task: str) -> AgentResult | None:
        """"Create a Lead: ..." for any record that has no tool of its own, and the replies to its questions: handed to the site's create_document (agent/erp/document_flow.py)."""
        from .erp.document_flow import create_document

        hosts: dict[str, Host] = {}

        def call(name: str, args: dict) -> tuple[bool, str]:
            svc = service_by_id(name.split("__")[0])
            host = hosts.setdefault(svc.id, specialist_host(toolbox, svc, read_only))
            if cb.on_working:
                cb.on_working("Checking the details")
            out = host.call_tool(name, args)
            return out.ok, out.text

        if read_only:
            return None
        try:
            got = create_document(task, call)
        except Exception:  # noqa: BLE001 - any trouble: the specialists answer as before
            return None
        if got is None:
            return None
        agent_id, reply = got
        trail.append(agent_id)
        step = Step(f"{service_by_id(agent_id).label} prepared the record", ok=True)
        if cb.on_agent:
            cb.on_agent(agent_id)
        if cb.on_step:
            cb.on_step(step)
        if cb.on_delta:
            cb.on_delta(reply)
        return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=[step]), trail)

    def _record_request(task: str) -> AgentResult | None:
        """List / show / change / delete any record, and the "yes" to a deletion question: handed to the site's schema tools (agent/erp/record_flow.py)."""
        from .erp.record_flow import record_request

        hosts: dict[str, Host] = {}

        def call(name: str, args: dict) -> tuple[bool, str]:
            svc = service_by_id(name.split("__")[0])
            host = hosts.setdefault(svc.id, specialist_host(toolbox, svc, read_only))
            if cb.on_working:
                cb.on_working("Checking the records")
            out = host.call_tool(name, args)
            return out.ok, out.text

        if read_only:
            return None
        last = next((m["content"] for m in reversed(history[:-1]) if m.get("role") == "assistant" and isinstance(m.get("content"), str)), "")
        try:
            recent = "\n".join(m["content"] for m in history[-8:-1] if m.get("role") == "assistant" and isinstance(m.get("content"), str))
            got = record_request(task, last, call, recent)
        except Exception:  # noqa: BLE001 - any trouble: the specialists answer as before
            return None
        if got is None:
            return None
        agent_id, reply = got
        trail.append(agent_id)
        step = Step(f"{service_by_id(agent_id).label} handled the record", ok=True)
        if cb.on_agent:
            cb.on_agent(agent_id)
        if cb.on_step:
            cb.on_step(step)
        if cb.on_delta:
            cb.on_delta(reply)
        return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=[step]), trail)

    def _create_invoice(task: str) -> AgentResult | None:
        """"Create an invoice for X" and the replies to its questions: read in code and handed to the site's invoice function (agent/erp/invoice_flow.py)."""
        from .erp.invoice_flow import create_invoice

        hosts: dict[str, Host] = {}

        def call(name: str, args: dict) -> tuple[bool, str]:
            svc = service_by_id(name.split("__")[0])
            host = hosts.setdefault(svc.id, specialist_host(toolbox, svc, read_only))
            if cb.on_working:
                cb.on_working("Checking the invoice details")
            out = host.call_tool(name, args)
            return out.ok, out.text

        if read_only:
            return None
        try:
            got = create_invoice(task, call)
        except Exception:  # noqa: BLE001 - any trouble: the specialists answer as before
            return None
        if got is None:
            return None
        agent_id, reply = got
        trail.append(agent_id)
        step = Step(f"{service_by_id(agent_id).label} prepared the invoice", ok=True)
        if cb.on_agent:
            cb.on_agent(agent_id)
        if cb.on_step:
            cb.on_step(step)
        if cb.on_delta:
            cb.on_delta(reply)
        return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=[step]), trail)

    def preroute() -> AgentResult | None:
        """Place the task by keyword (agent/erp/orchestrator.py) and run those specialists directly, one after
        the other (a local model serves one request at a time anyway). The guide model only merges several
        answers; one successful answer is relayed as it is. None = the task could not be placed (for example a
        follow-up such as "and for Demo UK?"): the guide model, which sees the whole conversation, takes over."""
        from .erp.orchestrator import plan

        task = next((m["content"] for m in reversed(history) if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
        task = pending_request(history) or task
        task = _access_follow_up(task, history)
        from .erp.document_flow import ADVISORY

        if ADVISORY.search(task[:400]):
            return None  # a plan or strategy is the guide model's to write, from figures its specialists read: no keyword placement, no form
        made = _create_invoice(task)
        if made is not None:
            return made
        made = _create_document(task)
        if made is not None:
            return made
        made = _ranked_list(task)
        if made is not None:
            return made
        made = _record_request(task)
        if made is not None:
            return made
        written = _long_report(task)
        if written is not None:
            return written
        from .structure import load as load_structure

        routed = plan(task, structure=load_structure(ctx.state_dir).get("doctypes"))
        if routed.fallback:
            return None
        if cb.on_agent:
            cb.on_agent(CONCIERGE_ID)
        quick = _quick_answer(task)
        if quick is not None:
            return quick
        answers: list[tuple[Service, Outcome]] = []
        steps: list[Step] = []
        for a in routed.assignments:
            svc = service_by_id(a.module)
            out = run_specialist(svc, a.request)
            step = Step(f"{svc.label} answered", ok=out.ok, error="" if out.ok else out.text[:300])
            steps.append(step)
            if cb.on_step:
                cb.on_step(step)
            answers.append((svc, out))
        if len(answers) == 1 and answers[0][1].ok:
            reply = answers[0][1].text
            if cb.on_delta:
                cb.on_delta(reply)
            return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=steps), trail)
        if answers and all(out.ok and svc.id in rendered for svc, out in answers):  # every answer is already written: no model call to merge them
            reply = "\n\n".join(f"### {svc.label}\n\n{out.text}" for svc, out in answers)
            if cb.on_delta:
                cb.on_delta(reply)
            return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=steps), trail)
        digest = "\n\n".join(f"## {svc.label}\n{out.text}" for svc, out in answers)
        earlier = history[:-1] if history and history[-1].get("role") == "user" else history
        merged = run_loop(
            turn,
            LoopOptions(
                system=system_prompt(concierge_role(), memories, read_only, today),
                history=[
                    *earlier,
                    {
                        "role": "user",
                        "content": task + "\n\n---\nAnswers from the module agents you asked:\n\n" + digest
                        + "\n\nWrite one clear reply to my request from these answers, formatted for reading (bullets, tables and bold figures; keep any table and any `backticked` name as it is). Keep their numbers, currencies "
                        "and dates exactly. If one of them could not answer, say so.",
                    },
                ],
                host=Host(),
                max_steps=1,  # one model turn, no tools: the answers are already in hand
                max_calls=0,
                on_delta=cb.on_delta,
                on_discard=cb.on_discard,
                should_stop=cb.should_stop,
            ),
        )
        merged.steps = steps + merged.steps
        if not (merged.reply or "").strip():  # the modules answered but nothing readable came out: say so rather than show a blank bubble
            merged.reply = ("I gathered the figures but could not write them up this time. Ask again, or name the one thing you want, for example "
                            "\"open sales invoices for Example Homes\".")
            if cb.on_delta:
                cb.on_delta(merged.reply)
        return AgentResult(CONCIERGE_ID, merged, trail)

    if agent == CONCIERGE_ID and preroute_enabled():
        routed_result = preroute()
        if routed_result is not None:
            return routed_result

    if agent == CONCIERGE_ID:
        host: Host = concierge_host(toolbox, run_specialist, read_only)
        role = concierge_role()
        steps_default, calls_default = 8, 12
    else:
        svc = service_by_id(agent)
        if svc is None:
            raise ValueError(f"Unknown agent {agent!r}. Choose one of: {', '.join(agent_ids())}.")
        host = _offer(specialist_host(toolbox, svc, read_only), next((m["content"] for m in reversed(history) if m.get("role") == "user" and isinstance(m.get("content"), str)), ""))
        role = svc.role
        history = _history_with_dictionary(history, svc.id)
        steps_default, calls_default = 12, 40
        if cb.on_agent:
            cb.on_agent(svc.id)
    if agent == CONCIERGE_ID and cb.on_agent:
        cb.on_agent(CONCIERGE_ID)

    task = next((m["content"] for m in reversed(history) if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
    result = run_loop(
        turn,
        LoopOptions(
            system=system_prompt(role, memories, read_only, today),
            history=history,
            host=host,
            max_steps=max_steps or steps_default,
            max_calls=max_calls or calls_default,
            on_delta=cb.on_delta,
            on_working=cb.on_working,
            on_step=cb.on_step,
            on_discard=cb.on_discard,
            should_stop=cb.should_stop,
            finalize=_finalizer(task) if agent != CONCIERGE_ID else None,
            commentary=_commentator(task, turn) if agent != CONCIERGE_ID else None,
        ),
    )
    if agent != CONCIERGE_ID and not result.rendered:
        checked = _checked(result.reply, result.evidence, task)
        if checked != result.reply:  # the model's streamed text was not backed by the data: replace it
            if cb.on_discard:
                cb.on_discard()
            if cb.on_delta:
                cb.on_delta(checked)
            result.reply = checked
    return AgentResult(agent=agent, result=result, trail=trail)
