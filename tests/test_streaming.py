import asyncio
from types import SimpleNamespace as NS

import pytest
from fakes import FakeAdapter, text, tool_call

from pcoder.agent.streaming import Cancelled, LLMStreamer, StreamInterrupted
from pcoder.provider.adapter import AuthRejected, LLMChunk, ProviderError
from pcoder.provider.openai_compat import translate_chunk


async def collect(streamer, **kw):
    return [x async for x in streamer.stream([], None, max_tokens=10, **kw)]


async def test_streams_tokens_and_final():
    s = LLMStreamer(FakeAdapter([text("hi")]))
    items = await collect(s)
    assert items[0] == ("token", "hi")
    assert items[-1][1].text == "hi"


async def test_tool_call_fragments_are_joined():
    s = LLMStreamer(FakeAdapter([tool_call("read_file", '{"path": "a.py"}')]))
    final = (await collect(s))[-1][1]
    assert final.tool_calls[0].arguments == '{"path": "a.py"}'
    assert final.tool_calls[0].name == "read_file"


async def test_retries_before_first_chunk_then_succeeds():
    s = LLMStreamer(FakeAdapter([[ProviderError("boom")], text("ok")]), base_delay=0)
    items = await collect(s)
    assert items[0][0] == "retry"
    assert items[-1][1].text == "ok"


async def test_gives_up_after_retry_max():
    s = LLMStreamer(FakeAdapter([[ProviderError("boom")]]), retry_max=3, base_delay=0)
    with pytest.raises(ProviderError):
        await collect(s)


async def test_auth_not_retried():
    adapter = FakeAdapter([[AuthRejected("401")], text("never")])
    with pytest.raises(AuthRejected):
        await collect(LLMStreamer(adapter, base_delay=0))
    assert adapter.calls == 1


async def test_mid_stream_failure_is_not_silently_retried():
    adapter = FakeAdapter([[LLMChunk(text="part"), ProviderError("drop")]])
    with pytest.raises(StreamInterrupted):
        await collect(LLMStreamer(adapter, base_delay=0))
    assert adapter.calls == 1


async def test_silence_watchdog_triggers_retry():
    class Hang:
        calls = 0

        async def stream_chat(self, *a, **k):
            Hang.calls += 1
            if Hang.calls == 1:
                await asyncio.sleep(10)
            yield LLMChunk(text="late")

    s = LLMStreamer(Hang(), chunk_timeout=0.05, base_delay=0)
    items = await collect(s)
    assert items[0][0] == "retry"
    assert items[-1][1].text == "late"


async def test_cancellation_interrupts_stream():
    class Slow:
        async def stream_chat(self, *a, **k):
            await asyncio.sleep(10)
            yield LLMChunk(text="x")

    ev = asyncio.Event()
    asyncio.get_running_loop().call_later(0.05, ev.set)
    with pytest.raises(Cancelled):
        await collect(LLMStreamer(Slow()), cancellation=ev)


def test_translate_chunk_maps_sdk_shape():
    raw = NS(
        usage=None,
        choices=[
            NS(
                finish_reason=None,
                delta=NS(
                    content="a",
                    reasoning_content="r",
                    tool_calls=[NS(index=0, id="x", function=NS(name="f", arguments="{}"))],
                ),
            )
        ],
    )
    c = translate_chunk(raw)
    assert (c.text, c.reasoning) == ("a", "r")
    assert c.tool_calls[0].name == "f"
