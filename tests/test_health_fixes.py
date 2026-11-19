"""Regression test: the spend ledger is written from worker threads (embeddings, sub-agents)."""

from __future__ import annotations

import concurrent.futures

from pcoder.ledger import Ledger


def test_ledger_can_be_written_from_another_thread(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    try:
        def write(n):
            ledger.record("root", "embed:model", n, 0, 0, n)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write, range(40)))  # an embedding call finishing in a worker thread
        assert ledger.spent_today() == sum(range(40))
        assert ledger.dollars_today() == sum(range(40)) / 1_000_000
    finally:
        ledger.close()


async def test_an_empty_model_reply_is_reported_not_silent(tmp_path):
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).parent))
    from fakes import FakeAdapter

    from pcoder.agent.loop import AgentLoop
    from pcoder.agent.streaming import LLMStreamer
    from pcoder.provider.adapter import LLMChunk
    from pcoder.ui_tui import PcoderApp, PromptBox

    empty = [LLMChunk(finish_reason="stop", usage={"prompt_tokens": 5, "completion_tokens": 0})]

    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter([empty, empty, empty]), base_delay=0), [],
                         context_limit=32000, token_budget=10**6)

    app = PcoderApp(make_loop, model_label="T", root=tmp_path, session_budget=10**6, daily_budget=10**6)
    async with app.run_test(size=(110, 36)) as pilot:
        app.query_one(PromptBox).text = "hello"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert any("sent an empty reply" in line for line in app.plain_log)
