import logging

import pytest
from fakes import FakeAdapter, text, tool_call

from pcoder import logs
from pcoder.agent.loop import AgentLoop, ToolDef
from pcoder.agent.streaming import LLMStreamer
from pcoder.logs import LOG_NAME, setup_logging, tail
from pcoder.security import register_secret
from pcoder.ui_tui import PcoderApp, PromptBox


@pytest.fixture(autouse=True)
def clean_logging():
    root = logging.getLogger("pcoder")
    before, propagate, level = list(root.handlers), root.propagate, root.level
    yield
    for handler in list(root.handlers):
        if handler not in before:
            root.removeHandler(handler)
            handler.close()
    root.propagate, root.level = propagate, level


def test_setup_writes_a_file_and_is_idempotent(tmp_path):
    path = setup_logging(tmp_path)
    assert path == tmp_path / LOG_NAME
    assert setup_logging(tmp_path) == path
    logging.getLogger("pcoder.test").info("hello log")
    for handler in logging.getLogger("pcoder").handlers:
        handler.flush()
    assert path.read_text(encoding="utf-8").count("hello log") == 1  # not written twice
    assert len([h for h in logging.getLogger("pcoder").handlers if getattr(h, logs._MARK, None)]) == 1


def test_secrets_are_redacted_before_they_reach_the_file(tmp_path):
    register_secret("supersecretvalue-xyz-123")
    path = setup_logging(tmp_path)
    log = logging.getLogger("pcoder.test")
    log.warning("calling with key supersecretvalue-xyz-123 and api_key=abcdef123456")
    log.warning("formatted %s", "password = hunter22xyz")
    for handler in logging.getLogger("pcoder").handlers:
        handler.flush()
    content = path.read_text(encoding="utf-8")
    assert "supersecretvalue-xyz-123" not in content and "abcdef123456" not in content
    assert "hunter22xyz" not in content and "[REDACTED" in content


def test_log_files_rotate(tmp_path, monkeypatch):
    monkeypatch.setattr(logs, "MAX_BYTES", 2000)
    setup_logging(tmp_path)
    log = logging.getLogger("pcoder.test")
    for i in range(200):
        log.info("line number %d with some padding to fill the file quickly", i)
    for handler in logging.getLogger("pcoder").handlers:
        handler.flush()
    assert (tmp_path / "pcoder.log.1").exists()


def test_tail_shows_the_end_or_says_there_is_none(tmp_path):
    assert "no log yet" in tail(tmp_path)
    setup_logging(tmp_path)
    for i in range(30):
        logging.getLogger("pcoder.test").info("entry %d", i)
    for handler in logging.getLogger("pcoder").handlers:
        handler.flush()
    shown = tail(tmp_path, lines=5)
    assert "entry 29" in shown and "entry 24" not in shown and str(tmp_path) in shown


async def test_the_loop_logs_what_happened_but_never_the_conversation(tmp_path, caplog):
    logging.getLogger("pcoder").propagate = True  # let caplog see the records
    schema = {"name": "echo", "description": "d", "parameters": {"type": "object", "properties": {}}}
    tool = ToolDef("echo", schema, lambda a: "SECRET FILE CONTENTS")
    loop = AgentLoop(LLMStreamer(FakeAdapter([tool_call("echo", "{}"), text("my private answer")]),
                                 base_delay=0), [tool])
    with caplog.at_level(logging.INFO, logger="pcoder.loop"):
        [e async for e in loop.run("my private question")]
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("model call: prompt=5 completion=2") for m in messages)
    assert any(m.startswith("tool echo ok=True") and "output=" in m for m in messages)
    joined = "\n".join(messages)
    for private in ("my private question", "my private answer", "SECRET FILE CONTENTS"):
        assert private not in joined


async def test_guard_actions_and_failures_are_logged(tmp_path, caplog):
    logging.getLogger("pcoder").propagate = True
    from pcoder.provider.adapter import ProviderError

    loop = AgentLoop(LLMStreamer(FakeAdapter([[ProviderError("boom")]]), retry_max=0, base_delay=0), [])
    with caplog.at_level(logging.INFO, logger="pcoder.loop"):
        events = [e async for e in loop.run("go")]
    assert events[-1]["stop_reason"] == "error"
    assert any(r.levelno == logging.ERROR and "model request failed" in r.getMessage()
               for r in caplog.records)


async def test_full_screen_log_command_shows_the_tail(tmp_path, monkeypatch):
    from pcoder import ui_tui

    monkeypatch.setattr(ui_tui, "tail", lambda: "LOGFILE\nrecent entry one")

    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter([text("ok")]), base_delay=0), [])

    app = PcoderApp(make_loop, model_label="M", root=tmp_path, session_budget=1, daily_budget=1)
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "/log"
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert any("recent entry one" in line for line in app.plain_log)
