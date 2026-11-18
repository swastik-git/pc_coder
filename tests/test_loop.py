from fakes import FakeAdapter, text, tool_call

from pcoder.agent.loop import AgentLoop, ToolDef
from pcoder.agent.streaming import LLMStreamer
from pcoder.provider.adapter import AuthRejected, LLMChunk

ECHO = ToolDef(
    "echo",
    {"name": "echo", "description": "echo", "parameters": {"type": "object", "properties": {}}},
    lambda a: f"echo:{a.get('v')}",
)


def make(script, tools=None, **kw):
    return AgentLoop(LLMStreamer(FakeAdapter(script), base_delay=0), tools, **kw)


async def run(loop, prompt="go", **kw):
    return [e async for e in loop.run(prompt, **kw)]


def types(events):
    return [e["type"] for e in events]


async def test_plain_answer():
    events = await run(make([text("hello")]))
    assert events[-1] == {"type": "done", "stop_reason": "end_turn", "steps": 1}
    assert "token" in types(events)


async def test_one_tool_call_then_answer():
    loop = make([tool_call("echo", '{"v": 1}'), text("done")], [ECHO])
    events = await run(loop)
    out = next(e for e in events if e["type"] == "tool_output")
    assert out["text"] == "echo:1"
    assert events[-1]["steps"] == 2
    assert loop.messages[-2]["role"] == "tool"


async def test_unknown_tool_and_bad_args_reported_to_model():
    loop = make([tool_call("nope", "{}"), tool_call("echo", "not json"), text("ok")], [ECHO])
    events = await run(loop)
    outs = [e["text"] for e in events if e["type"] == "tool_output"]
    assert "unknown tool" in outs[0]
    assert "invalid tool arguments" in outs[1]
    assert events[-1]["stop_reason"] == "end_turn"


async def test_tool_exception_is_contained():
    boom = ToolDef("boom", ECHO.schema | {"name": "boom"}, lambda a: 1 / 0)
    events = await run(make([tool_call("boom", "{}"), text("ok")], [boom]))
    end = next(e for e in events if e["type"] == "tool_end")
    assert end["ok"] is False


async def test_step_cap():
    loop = make([tool_call("echo", "{}")], [ECHO], max_steps=3)
    events = await run(loop)
    assert events[-1] == {"type": "done", "stop_reason": "max_steps", "steps": 3}


async def test_empty_completion_retried_then_ok():
    events = await run(make([[LLMChunk(finish_reason="stop")], text("fine")]))
    assert "recovery" in types(events)
    assert events[-1]["stop_reason"] == "end_turn"


async def test_auth_error_ends_turn_with_error_event():
    events = await run(make([[AuthRejected("401")]]))
    assert types(events)[-2:] == ["error", "done"]
    assert events[-1]["stop_reason"] == "auth_error"
