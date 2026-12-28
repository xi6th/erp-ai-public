from agent.erp.commentary import commentary
from agent.loop import LoopOptions, run_loop
from agent.types import TurnResult

TABLE = "Net sales this year: NGN 12,298,556,553 from 51196 invoices.\n\n| Company | Net sales |\n|---|---|\n| Example Homes | NGN 610,000,000 |"


def _says(text):
    return lambda messages, tools, on_delta: TurnResult(200, text, [], "stop")


def test_grounded_sentences_are_kept():
    out = commentary(_says("Yes, that is the whole year. Example Homes stands out at NGN 610,000,000. Want it by month?"), "is this everything", TABLE, [TABLE])
    assert out and "Example Homes" in out


def test_an_unsupported_figure_drops_the_sentences():
    assert commentary(_says("Sales were NGN 999,999,999 overall."), "is this everything", TABLE, [TABLE]) is None


def test_a_table_or_heading_is_refused():
    assert commentary(_says("| a | b |"), "q", TABLE, [TABLE]) is None


def test_loop_puts_the_sentences_above_the_exact_table():
    seen = []
    turn = lambda m, t, cb: TurnResult(200, "", [], "stop")
    out = run_loop(turn, LoopOptions(system="s", history=[{"role": "user", "content": "q"}], on_working=seen.append,
                                     finalize=lambda calls: None, commentary=lambda text, calls: "Nice."))
    assert out.reply == ""  # no finalize answer: commentary is never applied to a model-worded reply


def test_a_silent_model_is_asked_once_more():
    replies = iter(["", "That is not something the ERP records hold, but I can show sales by customer."])
    seen = []

    def turn(messages, tools, on_delta):
        seen.append(messages[-1]["content"])
        return TurnResult(200, next(replies), [], "stop")

    out = run_loop(turn, LoopOptions(system="s", history=[{"role": "user", "content": "marketing plan?"}]))
    assert out.reply.startswith("That is not") and "You wrote nothing" in seen[1]


def test_an_answer_filed_as_reasoning_is_still_the_answer(monkeypatch):
    import io, json
    from agent import client as cl

    def sse(*deltas, finish="stop"):
        lines = [f"data: {json.dumps({'choices': [{'delta': d}]})}\n" for d in deltas] + [f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': finish}]})}\n", "data: [DONE]\n"]
        return io.BytesIO("".join(lines).encode())

    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def run(body):
        monkeypatch.setattr(cl.urllib.request, "urlopen", lambda *a, **k: R(body.read()))
        return cl.ChatClient().turn([{"role": "user", "content": "hi"}], [], None)

    assert run(sse({"reasoning": "Hello! I can "}, {"reasoning": "help with your ERP."})).content == "Hello! I can help with your ERP."
    assert run(sse({"reasoning": "thinking...", "content": None}, finish="length")).content == ""  # a cut-off thought is not an answer
    assert run(sse({"reasoning": "hmm"}, {"content": "Hi!"})).content == "Hi!"


def test_a_count_question_shows_the_lead_and_a_short_table():
    from agent.erp.render import trim_tables

    md = "There are 12 things.\n\n| a | b |\n|---|---|\n" + "\n".join(f"| r{i} | {i} |" for i in range(12)) + "\n\nend"
    out = trim_tables(md)
    assert out.count("| r") == 8 and "Showing 8 of 12" in out and out.endswith("end")
    assert trim_tables("| a |\n|---|\n| 1 |\n| 2 |") == "| a |\n|---|\n| 1 |\n| 2 |"


def test_claims_about_data_quality_are_dropped():
    said = "There are 61 companies. A few entries have long addresses or notes, like ACME. Want details?"
    assert commentary(_says(said), "how many companies", "Companies (61)\n\n| Company |\n|---|\n| ACME |", []) is None


def test_which_do_i_have_access_to_after_companies_means_the_companies():
    from agent.runtime import _access_follow_up

    hist = [{"role": "user", "content": "which companies are there"}, {"role": "assistant", "content": "Companies (61) ..."}, {"role": "user", "content": "which do i have access to"}]
    assert _access_follow_up("which do i have access to", hist) == "Which companies are in the system?"
    assert _access_follow_up("which do i have access to", [{"role": "user", "content": "x"}]) == "which do i have access to"


def test_a_plan_request_is_advice_not_a_record():
    from agent.erp.document_flow import is_create_request

    for q in ("make a marketing plan for our company", "Create a business plan for the entire operations", "build a growth strategy"):
        assert not is_create_request(q)
    assert is_create_request("create a Lead: First Name Ada")
