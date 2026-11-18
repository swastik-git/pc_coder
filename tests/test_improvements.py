from fakes import FakeAdapter, text

from pcoder.agent.loop import CLEARED_TOOL_OUTPUT, AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.session import load_session, save_session


def _loop(limit):
    return AgentLoop(LLMStreamer(FakeAdapter([text("ok")])), context_limit=limit)


def test_trim_clears_only_old_tool_output_when_over_budget():
    loop = _loop(limit=100)
    loop.messages = [{"role": "system", "content": "s"}]
    for i in range(3):
        loop.messages.append({"role": "user", "content": "u" * 50})
        loop.messages.append({"role": "tool", "tool_call_id": str(i), "content": "x" * 500})
    loop.messages += [{"role": "assistant", "content": "a"}] * 6
    cleared = loop.trim_old_tool_output(keep_recent=6)
    assert cleared == 3
    assert all(m["content"] == CLEARED_TOOL_OUTPUT for m in loop.messages if m["role"] == "tool")
    assert loop.messages[0]["content"] == "s"  # system prompt untouched


def test_trim_does_nothing_under_budget():
    loop = _loop(limit=10_000)
    loop.messages.append({"role": "tool", "tool_call_id": "1", "content": "small"})
    assert loop.trim_old_tool_output() == 0


def test_session_round_trip(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    save_session(root, msgs, {"prompt": 7, "completion": 3}, base=tmp_path / "store")
    assert load_session(root, base=tmp_path / "store") == (msgs, {"prompt": 7, "completion": 3})
    assert load_session(tmp_path / "other", base=tmp_path / "store") is None


def test_load_messages_replaces_saved_system_prompt():
    loop = _loop(limit=None)
    loop.load_messages([{"role": "system", "content": "OLD"}, {"role": "user", "content": "q"}])
    assert loop.messages[0]["content"] != "OLD"
    assert loop.messages[1] == {"role": "user", "content": "q"}
