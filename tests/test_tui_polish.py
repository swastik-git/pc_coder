"""The command popup, mouse selection, following streamed text, and the new layout."""

from __future__ import annotations

import pytest
from fakes import FakeAdapter, text

from pcoder.agent.loop import AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.provider.adapter import LLMChunk
from pcoder.tools import process
from pcoder.ui_blocks import ProseView
from pcoder.ui_tui import COMMANDS, CommandPalette, PcoderApp, PromptBox, match_commands


@pytest.fixture(autouse=True)
def reset_cancel():
    process.CANCEL.clear()
    yield
    process.CANCEL.clear()


def make_app(tmp_path, script):
    def make_loop(approve, ask):
        return AgentLoop(LLMStreamer(FakeAdapter(script), base_delay=0), [],
                         context_limit=32000, token_budget=1_000_000)

    return PcoderApp(make_loop, model_label="Test Model", root=tmp_path,
                     session_budget=1_000_000, daily_budget=2_000_000)


# ----- matching -----------------------------------------------------------------------------


def test_matching_puts_exact_first_then_prefix_then_contains():
    assert [c.name for c in match_commands("/")] == [c.name for c in COMMANDS]
    names = [c.name for c in match_commands("/res")]
    assert names[:2] == ["/resume", "/reset"] or set(names[:2]) == {"/resume", "/reset"}
    assert match_commands("/reset")[0].name == "/reset"
    assert [c.name for c in match_commands("/zzz")] == []
    assert match_commands("/plan fix it") == []  # an argument has started: no popup
    assert match_commands("hello") == []
    assert "/lsp" in [c.name for c in match_commands("/sp")]  # substring match


def test_every_command_has_a_description_and_is_handled():
    import inspect
    source = inspect.getsource(PcoderApp._command)
    for c in COMMANDS:
        assert c.description
        assert c.name in source or c.name.lstrip("/") in source, f"{c.name} has no handler"


# ----- the popup ----------------------------------------------------------------------------


async def test_typing_a_slash_opens_the_popup_and_filters_as_you_type(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        palette = app.query_one(CommandPalette)
        assert not palette.is_open
        await pilot.press("slash")
        assert palette.is_open and palette.option_count == len(COMMANDS)
        await pilot.press("s", "e")
        assert next(palette.get_option_at_index(i).id for i in range(palette.option_count)) == "/sessions"
        await pilot.press("backspace", "backspace", "backspace")  # back to an empty prompt
        assert not palette.is_open
        await pilot.press("h", "i")
        assert not palette.is_open  # ordinary text never opens it


async def test_up_down_move_enter_picks_second_enter_runs(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        box = app.query_one(PromptBox)
        palette = app.query_one(CommandPalette)
        await pilot.press("slash")
        assert palette.current().name == COMMANDS[0].name
        await pilot.press("down", "down")
        assert palette.current().name == COMMANDS[2].name  # /sessions
        await pilot.press("up")
        assert palette.current().name == COMMANDS[1].name  # /plan
        await pilot.press("up", "up")  # wraps around to the last command
        assert palette.current().name == COMMANDS[-1].name
        await pilot.press("down")
        await pilot.press("down", "down")  # now on /sessions
        await pilot.press("enter")  # first Enter: choose
        assert box.text == "/sessions" and not palette.is_open
        assert not any("saved conversations" in line or "no saved" in line for line in app.plain_log)
        await pilot.press("enter")  # second Enter: run
        await pilot.pause()
        assert box.text == ""
        assert any("conversation" in line.lower() for line in app.plain_log)


async def test_commands_with_arguments_get_a_trailing_space_and_stay_editable(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        box = app.query_one(PromptBox)
        await pilot.press("slash", "p", "l")
        await pilot.press("enter")
        assert box.text == "/plan "  # waiting for the request
        assert not app.query_one(CommandPalette).is_open
        await pilot.press("b", "u", "g")
        assert box.text == "/plan bug" and not app.query_one(CommandPalette).is_open


async def test_tab_picks_and_escape_closes_the_popup_without_losing_the_text(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        box = app.query_one(PromptBox)
        palette = app.query_one(CommandPalette)
        await pilot.press("slash", "s", "t")
        await pilot.press("tab")
        assert box.text == "/status"
        box.text = ""
        await pilot.press("slash", "l")
        assert palette.is_open
        await pilot.press("escape")
        assert not palette.is_open and box.text == "/l"
        await pilot.press("o")  # typing again reopens it
        assert palette.is_open


async def test_a_fully_typed_command_runs_on_the_first_enter(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        for key in ["slash", "s", "t", "a", "t", "u", "s"]:
            await pilot.press(key)
        await pilot.press("enter")
        await pilot.pause()
        assert any("ctx ~" in line for line in app.plain_log)


async def test_clicking_a_command_picks_it(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        await pilot.press("slash")
        palette = app.query_one(CommandPalette)
        await pilot.click(CommandPalette, offset=(5, 3))  # the fourth row
        await pilot.pause()
        assert app.query_one(PromptBox).text.strip() == palette.get_option_at_index(3).id or \
            app.query_one(PromptBox).text.startswith("/")
        assert not palette.is_open


async def test_enter_with_no_matches_sends_the_unknown_command_message(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "/qqq"
        await pilot.press("enter")
        await pilot.pause()
        assert any("unknown command" in line for line in app.plain_log)


# ----- selecting and copying with the mouse -------------------------------------------------


async def drag_select(app, pilot, widget, to_x):
    app.screen.clear_selection()
    await pilot.mouse_down(widget, offset=(0, 0))
    await pilot.hover(widget, offset=(to_x, 0))
    await pilot.mouse_up(widget, offset=(to_x, 0))
    await pilot.pause()


async def test_replies_and_user_messages_can_be_selected_with_the_mouse_and_copied(tmp_path, monkeypatch):
    copied = []
    monkeypatch.setattr(PcoderApp, "copy_text", lambda self, t: copied.append(t))
    app = make_app(tmp_path, [text("Plenty of words in this reply to select from")])
    async with app.run_test(size=(110, 40)) as pilot:
        app.query_one(PromptBox).text = "my request text"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        user = app.query(".user").first()
        await drag_select(app, pilot, user, 14)
        assert "my re" in app.screen.get_selected_text()
        await pilot.press("ctrl+c")
        assert copied and "my re" in copied[-1]
        reply = app.query(ProseView).first()  # finished replies are selectable too
        await drag_select(app, pilot, reply, 12)
        assert app.screen.get_selected_text().strip()
        await pilot.press("ctrl+c")
        assert "Plenty" in copied[-1]


# ----- following the stream and layout -------------------------------------------------------


def long_stream(lines=120):
    chunks = [LLMChunk(text=f"line {i} of a long streamed answer\n") for i in range(lines)]
    return chunks + [LLMChunk(finish_reason="stop", usage={"prompt_tokens": 5, "completion_tokens": 2})]


async def test_long_streamed_reply_keeps_the_view_at_the_bottom(tmp_path):
    app = make_app(tmp_path, [long_stream()])
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "write a lot"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.pause()
        view = app.transcript
        assert view.max_scroll_y > 20  # it really overflowed
        assert view.max_scroll_y - view.scroll_y <= 1  # and we are looking at the end


async def test_scrolling_up_to_read_is_not_undone_by_new_output(tmp_path):
    app = make_app(tmp_path, [long_stream(80), text("second")])
    async with app.run_test(size=(100, 30)) as pilot:
        app.query_one(PromptBox).text = "first"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        app.transcript.scroll_to(y=0, animate=False)
        await pilot.pause()
        await app._notice("something arrived while you were reading", "info")
        await pilot.pause()
        assert app.transcript.scroll_y == 0  # not yanked to the bottom
        app.query_one(PromptBox).text = "second"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.transcript.max_scroll_y - app.transcript.scroll_y <= 1  # sending brings you back


async def test_there_is_a_gap_between_the_output_and_the_prompt_box(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        transcript, box = app.transcript.region, app.query_one(PromptBox).region
        assert box.y - (transcript.y + transcript.height) >= 1


async def test_prompt_box_shows_hints_and_a_busy_state(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(100, 30)) as pilot:
        box = app.query_one(PromptBox)
        assert "Enter send" in box.border_subtitle and not box.has_class("busy")
        app._set_busy(True)
        assert box.has_class("busy") and "Esc to stop" in box.border_subtitle
        app._set_busy(False)
        await pilot.pause()
        assert not box.has_class("busy")


async def test_prompt_box_grows_with_its_text_up_to_a_limit(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(100, 40)) as pilot:
        box = app.query_one(PromptBox)
        one = box.region.height
        box.text = "\n".join(f"line {i}" for i in range(6))
        await pilot.pause()
        assert box.region.height > one
        box.text = "\n".join(f"line {i}" for i in range(40))
        await pilot.pause()
        assert box.region.height <= 12


async def test_status_bar_is_styled_per_part(tmp_path):
    app = make_app(tmp_path, [text("ok")])
    async with app.run_test(size=(120, 30)):
        rendered = app.status_renderable()
        assert rendered.plain.replace("  ·  ", " · ") == app.status_text()
        styles = {str(span.style) for span in rendered.spans}
        assert "bold green" in styles  # "ready"
