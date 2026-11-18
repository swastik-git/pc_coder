import sqlite3
from types import SimpleNamespace as NS

from fakes import FakeAdapter, text

from pcoder.agent.loop import SHRUNK_MARK, AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.config import load_config
from pcoder.ledger import Ledger
from pcoder.provider.openai_compat import translate_chunk
from pcoder.security import fence
from pcoder.ui_tui import PcoderApp, PromptBox


def test_translate_chunk_reads_cached_tokens_and_real_cost():
    usage = NS(prompt_tokens=2051, completion_tokens=3,
               prompt_tokens_details=NS(cached_tokens=2048), model_extra={"cost": 6.339e-05})
    chunk = translate_chunk(NS(usage=usage, choices=[]))
    assert chunk.usage == {"prompt_tokens": 2051, "completion_tokens": 3,
                           "cached_tokens": 2048, "cost_micro": 63}


def test_translate_chunk_without_cost_or_cache_details_gives_zeros():
    chunk = translate_chunk(NS(usage=NS(prompt_tokens=10, completion_tokens=2), choices=[]))
    assert chunk.usage["cached_tokens"] == 0 and chunk.usage["cost_micro"] == 0


def test_ledger_sums_real_dollars_and_migrates_an_old_database(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)  # the first version of the table had no cost columns
    conn.execute("CREATE TABLE calls (id INTEGER PRIMARY KEY, ts TEXT NOT NULL, root TEXT NOT NULL,"
                 " model TEXT NOT NULL, prompt_tokens INTEGER NOT NULL,"
                 " completion_tokens INTEGER NOT NULL)")
    conn.execute("INSERT INTO calls (ts, root, model, prompt_tokens, completion_tokens)"
                 " VALUES (datetime('now','localtime'), '/p', 'm', 100, 50)")
    conn.commit()
    conn.close()
    ledger = Ledger(path)
    ledger.record("/p", "m", 1000, 20, cached_tokens=800, cost_micro=1500)
    ledger.record("/p", "m", 10, 5, cost_micro=500)
    assert ledger.spent_today() == 100 + 50 + 1000 + 20 + 10 + 5
    assert abs(ledger.dollars_today() - 0.002) < 1e-9
    assert abs(ledger.dollars_this_month() - 0.002) < 1e-9
    ledger.close()


def test_usage_is_counted_with_cache_and_cost_and_reported_to_the_callback():
    seen = []
    loop = AgentLoop(LLMStreamer(FakeAdapter([text("x")])),
                     on_usage=lambda *a: seen.append(a))
    loop._count_usage({"prompt_tokens": 100, "completion_tokens": 10,
                       "cached_tokens": 64, "cost_micro": 42})
    assert seen == [(100, 10, 64, 42)]
    assert loop.usage_total["cached"] == 64 and loop.usage_total["cost_micro"] == 42
    assert loop.last_usage == {"prompt": 100, "completion": 10, "cached": 64}
    loop.usage_total = {"prompt": 5, "completion": 1}  # an older saved session has no new keys
    loop._count_usage({"prompt_tokens": 1, "completion_tokens": 1})
    assert loop.total_tokens() == 8


def test_old_tool_results_are_shortened_but_the_newest_stay_whole():
    loop = AgentLoop(LLMStreamer(FakeAdapter([text("x")])))
    big = fence("read_file", "A" * 3000 + "MIDDLE" + "Z" * 3000)
    for i in range(7):
        loop.messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": str(i), "type": "function", "function": {"name": "t", "arguments": "{}"}}]})
        loop.messages.append({"role": "tool", "tool_call_id": str(i), "content": big})
    assert loop.shrink_old_tool_output() == 3  # 7 results, the newest 4 stay whole
    tools = [m["content"] for m in loop.messages if m["role"] == "tool"]
    assert all(len(c) < 1200 and SHRUNK_MARK in c for c in tools[:3])
    assert tools[0].startswith("<untrusted_content") and tools[0].endswith("</untrusted_content>")
    assert all(c == big for c in tools[3:])
    assert loop.shrink_old_tool_output() == 0  # running it again changes nothing


async def test_summaries_use_the_cheaper_model_when_configured():
    adapter = FakeAdapter([text("## Goal\nsummary"), text("done")])
    loop = AgentLoop(LLMStreamer(adapter, base_delay=0), context_limit=200,
                     summary_model="cheap-model")
    for i in range(12):
        loop.messages.append({"role": "user", "content": f"old message {i} " * 10})
        loop.messages.append({"role": "assistant", "content": f"reply {i} " * 10})
    await loop._compact()
    assert adapter.models == ["cheap-model"]
    events = [e async for e in loop.run("go")]
    assert events[-1]["stop_reason"] == "end_turn"
    assert adapter.models[-1] is None  # normal requests use the main model


def test_summary_model_setting_is_optional(monkeypatch):
    for key in ("PCODER_SUMMARY_MODEL",):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PCODER_BASE_URL", "https://x/v1")
    monkeypatch.setenv("PCODER_API_KEY", "k")
    monkeypatch.setenv("PCODER_MODEL", "m")
    assert load_config(env_file=None).summary_model is None
    monkeypatch.setenv("PCODER_SUMMARY_MODEL", "small")
    assert load_config(env_file=None).summary_model == "small"


async def test_status_bar_shows_last_request_and_dollars(tmp_path, monkeypatch):

    ledger = Ledger(tmp_path / "l.sqlite")
    ledger.record("/p", "m", 100, 10, cost_micro=2500)

    def make_loop(approve, ask):
        reply = [__import__("pcoder.provider.adapter", fromlist=["LLMChunk"]).LLMChunk(
            text="hi", usage={"prompt_tokens": 321, "completion_tokens": 4, "cached_tokens": 256})]
        return AgentLoop(LLMStreamer(FakeAdapter([reply])), context_limit=32000)

    app = PcoderApp(make_loop, model_label="M", root=tmp_path, session_budget=1, daily_budget=1,
                    ledger=ledger)
    async with app.run_test(size=(120, 40)) as pilot:
        assert "$0.0025" in app.status_text()
        app.query_one(PromptBox).text = "hello"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "last request 321, 256 cached" in app.status_text()
        app.query_one(PromptBox).text = "/budget"
        await pilot.press("enter")
        await pilot.pause()
        assert any("$0.0025" in line for line in app.plain_log)
