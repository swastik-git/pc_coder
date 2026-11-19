"""Full-screen terminal UI built on Textual.

Layout: scrolling transcript on top, a multi-line prompt box, and a one-line status bar.
Enter sends, Ctrl+J adds a new line, Esc stops the current request, Ctrl+C stops it (or
quits when idle). Shell approvals and questions from the agent appear as dialogs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, Input, Label, OptionList, Rule, Static, TextArea
from textual.widgets.option_list import Option

from pcoder import __version__
from pcoder.agent.loop import APPROVED_TEXT, ZERO_USAGE, AgentLoop
from pcoder.agent.subagent import BackgroundAgents
from pcoder.clipboard import read_clipboard, write_clipboard
from pcoder.jobs import JobError, JobManager
from pcoder.ledger import Ledger
from pcoder.logs import tail
from pcoder.mdrender import render_markdown
from pcoder.session import ActiveSession, LoadedSession
from pcoder.tools import process
from pcoder.ui_blocks import (
    ActivityLine,
    AgentLine,
    AgentPanel,
    CodeBlock,
    DiffBlock,
    ShellBlock,
    StreamingReply,
    ToolLine,
    assistant_widgets,
    build_diff,
    describe_tool,
    parse_numbered_output,
    snapshot_file,
    strip_untrusted,
    summarise_agents,
)

log = logging.getLogger("pcoder.ui")
ARG_PREVIEW = 70
RENDER_INTERVAL = 0.05  # seconds between re-renders of the streaming reply
SPINNER = "|/-\\"
HELP_TEXT = (
    "Enter  send     Ctrl+J  new line     Esc  stop the request     Ctrl+V  paste\n"
    "Select text with the mouse and press Ctrl+C to copy it. With nothing selected, Ctrl+C stops\n"
    "the request (twice when idle: quit).\n"
    "Type /  to browse the commands: Up/Down to move, Enter to pick, Enter again to run."
)
WELCOME_TIPS = "Type / for commands  ·  Enter sends  ·  Ctrl+J new line  ·  Esc stops"


@dataclass(frozen=True)
class SlashCommand:
    name: str
    description: str
    takes_argument: bool = False


COMMANDS: tuple[SlashCommand, ...] = (
    SlashCommand("/help", "keyboard shortcuts and tips"),
    SlashCommand("/plan", "plan first and approve before any change (add a request to start)", True),
    SlashCommand("/sessions", "list saved conversations in this folder"),
    SlashCommand("/resume", "open a saved conversation (/resume 2, newest by default)", True),
    SlashCommand("/reset", "start a new conversation (the old one stays saved)"),
    SlashCommand("/status", "context size and token use"),
    SlashCommand("/budget", "spend limits (add 'reset' to clear the session counter)", True),
    SlashCommand("/jobs", "background jobs and agents (add 'stop <id>' to stop one)", True),
    SlashCommand("/lsp", "language servers installed and running"),
    SlashCommand("/mcp", "connected MCP servers"),
    SlashCommand("/log", "recent diagnostic log"),
    SlashCommand("/copy", "copy the last reply to the clipboard"),
    SlashCommand("/clear", "clear the screen"),
    SlashCommand("/exit", "quit pcoder"),
)


def match_commands(typed: str) -> list[SlashCommand]:
    """Commands for what has been typed after the slash: an exact match first, then names that
    start with it, then names that contain it."""
    word = typed.strip().lower()
    if not word.startswith("/") or any(ch.isspace() for ch in word):
        return []
    exact = [c for c in COMMANDS if c.name == word]
    starts = [c for c in COMMANDS if c.name.startswith(word) and c not in exact]
    inside = [c for c in COMMANDS if word[1:] in c.name[1:] and c not in exact and c not in starts]
    return exact + starts + inside


SHELL_TOOLS = frozenset({"run_shell", "run_tests", "run_lint", "run_build", "run_background"})
EDIT_TOOLS = frozenset({"edit_file", "multi_edit", "write_file"})
READ_PREVIEW_ROWS = 150
MAX_TOOL_OUTPUT_KEPT = 200_000

MakeLoop = Callable[[Any, Any], AgentLoop]  # (approve, ask) -> loop


class ApprovalScreen(ModalScreen[bool]):
    AUTO_FOCUS = "#deny"
    BINDINGS = [Binding("y", "allow", "Allow"), Binding("n,escape", "deny", "Deny")]  # noqa: RUF012

    def __init__(self, command: str, tier: str, reason: str) -> None:
        super().__init__()
        self._command, self._tier, self._reason = command, tier, reason

    def compose(self) -> ComposeResult:
        title = f"DANGER: {self._reason}" if self._tier == "danger" else "Run this command?"
        with Vertical(id="dialog", classes=self._tier):
            yield Label(title, id="dialog-title")
            yield Static(Text(self._command), id="dialog-body")
            with Horizontal(id="dialog-buttons"):
                yield Button("Allow (y)", variant="success", id="allow")
                yield Button("Deny (n)", variant="error", id="deny")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "allow")

    def action_allow(self) -> None:
        self.dismiss(True)

    def action_deny(self) -> None:
        self.dismiss(False)


class PlanScreen(ModalScreen[bool]):
    """Shows the agent's plan; nothing is changed until the user approves it."""

    AUTO_FOCUS = "#revise"  # Enter must not approve by accident
    BINDINGS = [Binding("y", "approve", "Approve"), Binding("n,escape", "revise", "Keep planning")]  # noqa: RUF012

    def __init__(self, plan: str) -> None:
        super().__init__()
        self._plan = plan

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label("Approve this plan?", id="dialog-title")
            with VerticalScroll(id="plan-body"):
                yield Static(render_markdown(self._plan))
            with Horizontal(id="dialog-buttons"):
                yield Button("Approve and run (y)", variant="success", id="approve")
                yield Button("Keep planning (n)", variant="warning", id="revise")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "approve")

    def action_approve(self) -> None:
        self.dismiss(True)

    def action_revise(self) -> None:
        self.dismiss(False)


class AskScreen(ModalScreen[str]):
    BINDINGS = [Binding("escape", "skip", "Skip")]  # noqa: RUF012

    def __init__(self, question: str, options: list[str]) -> None:
        super().__init__()
        self._question, self._options = question, options

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label("The agent has a question", id="dialog-title")
            yield Static(Text(self._question), id="dialog-body")
            for i, option in enumerate(self._options):
                yield Button(f"{i + 1}. {option}", id=f"option-{i}")
            yield Input(placeholder="or type your own answer and press Enter", id="answer")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        index = int(str(event.button.id).split("-")[1])
        self.dismiss(self._options[index])

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip())

    def action_skip(self) -> None:
        self.dismiss("")


class PromptBox(TextArea):
    """Multi-line input: Enter submits, Ctrl+J inserts a new line."""

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    async def _on_key(self, event: events.Key) -> None:
        palette_key = getattr(self.app, "palette_key", None)
        if palette_key is not None and palette_key(event.key):
            event.stop()  # the command list used Up/Down/Tab/Esc
            event.prevent_default()
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self.text))
            return
        if event.key in ("ctrl+j", "shift+enter"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        if event.key in ("ctrl+v", "ctrl+shift+v", "shift+insert"):
            # Textual's own Ctrl+V only knows its internal clipboard; use the system one.
            event.stop()
            event.prevent_default()
            pasted = read_clipboard() or self.app.clipboard
            if pasted:
                self.replace(pasted, *self.selection)
            return
        await super()._on_key(event)


class CommandPalette(OptionList):
    """The list of slash commands that pops up above the prompt when you type /."""

    can_focus = False  # the keyboard stays in the prompt box

    def show_for(self, typed: str) -> bool:
        matches = match_commands(typed)
        self.clear_options()
        if not matches:
            self.display = False
            return False
        width = max(len(c.name) for c in COMMANDS) + 2
        self.add_options([Option(Text.assemble((f"{c.name:<{width}}", "bold"), (c.description, "dim")),
                                 id=c.name) for c in matches])
        self.highlighted = 0
        self.display = True
        return True

    @property
    def is_open(self) -> bool:
        return bool(self.display)

    def current(self) -> SlashCommand | None:
        index = self.highlighted
        if index is None or index >= self.option_count:
            return None
        name = self.get_option_at_index(index).id
        return next((c for c in COMMANDS if c.name == name), None)

    def move(self, delta: int) -> None:
        if self.option_count:
            self.highlighted = ((self.highlighted or 0) + delta) % self.option_count
            self.scroll_to_highlight()

    def close(self) -> None:
        self.display = False


class PcoderApp(App[None]):
    TITLE = "pcoder"
    CSS = """
    Screen { layout: vertical; background: $background; }

    #transcript { height: 1fr; padding: 0 2; margin: 0 0 1 0;
                  scrollbar-size-vertical: 1; scrollbar-color: $primary 50%;
                  scrollbar-background: $background; }

    .user { background: $boost; border-left: thick $accent; margin: 1 0 0 0; padding: 0 1;
            text-style: bold; }
    .assistant { margin: 1 0 0 0; padding: 0 2; }
    #activity { height: 1; padding: 0 3; color: $text-muted; }
    .tool { color: $text-muted; padding: 0 1 0 3; }
    .info { color: $text-muted; padding: 0 1 0 3; }
    .notice { color: $warning; border-left: tall $warning; padding: 0 1; margin: 1 0 0 0; }
    .error { color: $error; border-left: thick $error; padding: 0 1; margin: 1 0 0 0; }
    .banner { border: round $primary; padding: 0 2; margin: 1 0 0 0; }

    .assistant-group { height: auto; margin: 0; }
    .assistant-group > .assistant { margin: 1 0 0 0; }
    .code-block { height: auto; margin: 1 0 0 3; border: round $panel-lighten-2; background: $surface; }
    .block-header { height: 1; background: $panel; padding: 0 1; }
    .block-path { width: 1fr; }
    .block-lang { width: auto; color: $text-muted; }
    .copy-button { width: auto; margin-left: 1; color: $text-muted; }
    .copy-button:hover { color: $accent; text-style: bold; }
    .code-body { height: auto; }
    .gutter { width: auto; min-width: 4; padding: 0 1; color: #6e7681; }
    .code-scroll { height: auto; width: 1fr; scrollbar-size-horizontal: 1; }
    .code-text { width: auto; padding: 0 1 0 0; }
    .diff-stats { height: 1; padding: 0 1; background: $panel; }
    .diff-row { height: auto; }
    .diff-row > .code-text { width: 1fr; }
    .diff-row.add { background: #12301f; }
    .diff-row.del { background: #34171b; }
    .diff-gap { height: 1; color: $text-muted; padding: 0 1; }
    .shell-block { height: auto; margin: 1 0 0 3; }
    .shell-head { height: 1; color: $text-muted; }
    .shell-body { height: auto; color: $text-muted; text-style: dim; padding: 0 0 0 2; }
    .turn-rule { color: $panel-lighten-2; margin: 1 0 0 0; }
    #agents { display: none; height: auto; max-height: 6; margin: 0 1; padding: 0 1;
              border: round $primary-darken-1; background: $surface; }
    #palette { display: none; height: auto; max-height: 9; margin: 0 1; padding: 0 1;
               border: round $primary-darken-1; background: $surface; scrollbar-size-vertical: 1; }
    #palette > .option-list--option-highlighted { background: $accent 35%; text-style: bold; }
    #palette:focus > .option-list--option-highlighted { background: $accent 35%; }

    #prompt { height: auto; min-height: 3; max-height: 10; margin: 0 1; padding: 0 1;
              border: round $primary; background: $surface; border-title-color: $text-muted;
              border-subtitle-color: $text-muted; }
    #prompt:focus { border: round $accent; border-title-color: $accent; }
    #prompt.busy { border: round $warning; border-title-color: $warning; }
    #prompt .text-area--cursor-line { background: transparent; }

    #status { height: 1; background: $panel; color: $text-muted; padding: 0 2; margin-top: 1; }

    ApprovalScreen, AskScreen, PlanScreen { align: center middle; background: $background 60%; }
    #plan-body { height: auto; max-height: 18; }
    #dialog { width: 80%; max-width: 100; height: auto; border: round $warning;
              background: $surface; padding: 1 2; }
    #dialog.danger { border: round $error; }
    #dialog-title { text-style: bold; margin-bottom: 1; }
    #dialog-buttons { height: auto; margin-top: 1; }
    Button { margin-right: 2; }
    """
    BINDINGS = [  # noqa: RUF012
        Binding("ctrl+c", "cancel_or_quit", "Stop", priority=True),
        Binding("escape", "cancel", "Stop"),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    def __init__(
        self,
        make_loop: MakeLoop,
        *,
        model_label: str,
        root: Path,
        session_budget: int,
        daily_budget: int,
        session: ActiveSession | None = None,
        resume_latest: bool = False,
        ledger: Ledger | None = None,
        notice: str | None = None,
        show_shell_logs: bool = True,
    ) -> None:
        super().__init__()
        self.show_shell_logs = show_shell_logs  # PCODER_SHOW_SHELL_LOGS
        self.model_label = model_label
        self.root = root
        self.session_budget = session_budget
        self.daily_budget = daily_budget
        self.session = session
        self._resume_latest = resume_latest
        self.closers: list[Callable[[], None]] = []  # run when the app exits
        self.jobs: JobManager | None = None
        self._job_drain: Callable[[], list[str]] | None = None
        self.agents: BackgroundAgents | None = None
        self._agent_drain: Callable[[], list[str]] | None = None
        self.runtime_start: Callable[[], Awaitable[list[str]]] | None = None  # e.g. connect MCP
        self.async_closers: list[Callable[[], Awaitable[None]]] = []
        self.mcp_status: Callable[[], list[str]] | None = None
        self.lsp_status: Callable[[], str] | None = None
        self._ledger = ledger
        self._startup_notice = notice
        self.loop: AgentLoop = make_loop(self.approve, self.ask)
        self.plain_log: list[str] = []  # everything shown, as plain text (used by tests)
        self._cancel = asyncio.Event()
        self._busy = False
        self._worker: Any = None
        self._cancel_presses = 0
        self._last_cancel = 0.0
        self._quit_armed = 0.0
        self._reply: StreamingReply | None = None
        self._reply_buf = ""
        self._flush_pending = False
        self._feed_lock = asyncio.Lock()
        self._running_tools: dict[str, str] = {}  # tool id -> what it is doing, for the status row
        self._thinking = ""  # "Thinking", "Reasoning", a recovery note ... shown while no tool runs
        self._waiting = ""  # "Waiting for your approval" while a dialog is open
        self._anim_frame = 0
        self._last_reply = ""
        self._tool_widgets: dict[str, ToolLine] = {}
        self._modal: ModalScreen[Any] | None = None
        self._today = 0
        self._today_usd = 0.0
        self._tick_count = 0
        self._palette_hidden_for: str | None = None
        self._turn_text_seen = False
        self._shell_blocks: dict[str, tuple[ShellBlock, float]] = {}
        self._tool_info: dict[str, tuple[str, dict[str, Any]]] = {}
        self._tool_outputs: dict[str, str] = {}
        self._edit_snapshots: dict[str, tuple[str, str | None]] = {}

    async def on_event(self, event: events.Event) -> None:
        """Pass events on, but survive one Textual race: a mouse press can land on a widget that was
        removed a moment ago (the screen's hit map is one frame behind), whose parent is already None."""
        try:
            await super().on_event(event)
        except AttributeError as exc:
            if isinstance(event, events.MouseDown) and "region" in str(exc):
                log.warning("ignored a mouse press on a widget that was just removed")
                return
            raise

    # ----- layout ---------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="transcript")
        yield AgentPanel(id="agents")
        yield ActivityLine(id="activity")
        yield CommandPalette(id="palette")
        yield PromptBox(id="prompt", soft_wrap=True, show_line_numbers=False,
                        placeholder="Ask pcoder to change, explain or debug something...")
        yield Static(id="status")

    async def on_mount(self) -> None:
        box = self._main(PromptBox)
        box.border_title = " message "
        box.border_subtitle = " Enter send · Ctrl+J new line · / commands "
        box.focus()
        self.transcript.anchor()  # follow new output unless you scroll up to read
        self._refresh_today()
        await self._append(
            Static(Text.assemble(("pcoder ", "bold cyan"), (f"v{__version__}  ", "dim"),
                                 (self.model_label, "bold"), ("\n" + str(self.root), "dim"),
                                 ("\n" + WELCOME_TIPS, "dim italic")),
                   classes="banner"),
            f"pcoder v{__version__} {self.model_label} {self.root}",
        )
        if self._startup_notice:
            await self._notice(self._startup_notice, "info")
        if self._resume_latest:
            await self._resume_command("")
        if self.runtime_start is not None:
            self.run_worker(self._start_runtime(), name="startup", group="startup", exclusive=False)
        self.set_interval(0.25, self._tick)
        self.set_interval(0.1, self._spin)  # spinners
        self._refresh_status()

    def _main(self, selector, kind=None):  # type: ignore[no-untyped-def]
        """Find a widget on the main screen, even while a dialog is shown on top of it."""
        screen = self.screen_stack[0]
        return screen.query_one(selector, kind) if kind else screen.query_one(selector)

    @property
    def transcript(self) -> VerticalScroll:
        return self._main("#transcript", VerticalScroll)

    async def _append(self, widget: Widget, plain: str = "") -> None:
        follow = self._following()
        await self.transcript.mount(widget)
        if follow:
            self.transcript.scroll_end(animate=False)
        if plain:
            self.plain_log.append(plain)

    def _following(self) -> bool:
        """True when the view is at the bottom (or close), so new output should keep it there.
        If you scrolled up to read something, new output does not pull you away."""
        view = self.transcript
        return view.max_scroll_y - view.scroll_y <= 3

    def _scroll_to_latest(self) -> None:
        self.transcript.anchor()
        self.transcript.scroll_end(animate=False)

    async def _notice(self, text: str, kind: str = "notice") -> None:
        await self._append(Static(Text(text), classes=kind), text)

    # ----- status bar -----------------------------------------------------

    def _refresh_today(self) -> None:
        if self._ledger is not None:
            self._today = self._ledger.spent_today()
            self._today_usd = self._ledger.dollars_today()

    def status_text(self, used: int | None = None) -> str:
        if used is None:
            used = self.loop.estimate_tokens(approximate_ok=True)
        limit = getattr(self.loop, "_context_limit", None)
        ctx = f"ctx ~{used:,}/{limit:,} ({min(100, round(100 * used / limit))}%)" if limit else \
            f"ctx ~{used:,}"
        state = f"{SPINNER[self._tick_count % len(SPINNER)]} working" if self._busy else "ready"
        if self.jobs is not None:
            running = self.jobs.running()
            if running:
                state += f" · {running} job{'s' if running != 1 else ''}"
        if self.agents is not None and self.agents.running():
            n = self.agents.running()
            state += f" · {n} agent{'s' if n != 1 else ''}"
        if self.loop.mode == "plan":
            state = "PLAN MODE · " + state
        last = self.loop.last_usage
        last_text = ""
        if last:
            cached = f", {last['cached']:,} cached" if last.get("cached") else ""
            last_text = f" · last request {last['prompt']:,}{cached}"
        return (f"{self.model_label} · {self.root.name} · {ctx}{last_text} · session "
                f"{self.loop.total_tokens():,} · today {self._today:,} (${self._today_usd:.4f})"
                f" · {state}")

    def status_renderable(self) -> Text:
        """The status line with colour: green when ready, yellow while working, red when the
        context is nearly full."""
        text = Text(no_wrap=True, overflow="ellipsis")
        used = self.loop.estimate_tokens(approximate_ok=True)  # once per refresh, not per part
        for i, part in enumerate(self.status_text(used).split(" · ")):
            if i:
                text.append("  ·  ", style="dim")
            style = ""
            if part.startswith("PLAN MODE"):
                style = "bold magenta"
            elif "working" in part:
                style = "bold yellow"
            elif part == "ready":
                style = "bold green"
            elif part.startswith("ctx"):
                style = self._ctx_style(used)
            elif part == self.model_label:
                style = "bold"
            text.append(part, style=style)
        return text

    def _ctx_style(self, used: int) -> str:
        limit = getattr(self.loop, "_context_limit", None)
        if not limit:
            return ""
        share = used / limit
        return "bold red" if share >= 0.85 else "yellow" if share >= 0.6 else "green"

    def _refresh_status(self) -> None:
        try:
            self._main("#status", Static).update(self.status_renderable())
        except (NoMatches, IndexError):
            pass  # the app is starting up or shutting down

    def set_jobs(self, jobs: JobManager, agents: BackgroundAgents | None = None) -> None:
        self.jobs = jobs
        self._job_drain = jobs.subscribe()  # the interface gets its own copy of each notice
        self.agents = agents
        self._agent_drain = agents.subscribe() if agents is not None else None

    def _tick(self) -> None:
        self._tick_count += 1
        if self._job_drain is not None:
            for note in self._job_drain():
                self.call_later(self._notice, note, "info")
        self._update_agents()
        self._refresh_status()

    def _spin(self) -> None:
        """Advance every spinner on screen (about ten frames a second)."""
        self._anim_frame += 1
        for block, _started in list(self._shell_blocks.values()):
            block.tick(self._anim_frame)
        for line in list(self._tool_widgets.values()):
            line.tick(self._anim_frame)
        with contextlib.suppress(NoMatches, IndexError):
            self._main(ActivityLine).tick(self._anim_frame)

    def _refresh_activity(self) -> None:
        """The one-line 'what is happening now' row above the prompt."""
        if not self._busy:
            label = ""
        elif self._waiting:
            label = self._waiting
        elif self._running_tools:
            labels = list(self._running_tools.values())
            label = labels[-1] if len(labels) == 1 else f"{len(labels)} steps in parallel: {labels[0]}"
        else:
            label = self._thinking
        with contextlib.suppress(NoMatches, IndexError):
            self._main(ActivityLine).set_label(label)

    def _update_agents(self) -> None:
        """Redraw the active-agents panel; when helpers finish, replace the panel with one line."""
        notes = self._agent_drain() if self._agent_drain is not None else []
        if self.agents is None:
            return
        lines = [AgentLine(r.id, r.question, r.status, r.activity, r.steps, r.seconds())
                 for r in self.agents.list()]
        try:
            finished = self._main(AgentPanel).update_agents(lines, self._tick_count)
        except (NoMatches, IndexError):
            return
        if finished:
            self.call_later(self._notice, summarise_agents(finished), "info")
        elif notes:  # a helper that ended before the panel ever saw it running
            for note in notes:
                self.call_later(self._notice, note, "info")

    # ----- input ----------------------------------------------------------

    # ----- the slash-command list ------------------------------------------

    def _palette(self) -> CommandPalette | None:
        try:
            return self._main(CommandPalette)
        except (NoMatches, IndexError):
            return None

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        palette = self._palette()
        if palette is None or not isinstance(event.text_area, PromptBox):
            return
        typed = event.text_area.text
        if typed == self._palette_hidden_for:
            return  # a command was just picked; keep the list closed until you type again
        self._palette_hidden_for = None
        palette.show_for(typed)

    def palette_key(self, key: str) -> bool:
        """Keys the prompt box hands over while the command list is open. True = consumed."""
        palette = self._palette()
        if palette is None or not palette.is_open:
            return False
        if key == "down":
            palette.move(1)
        elif key == "up":
            palette.move(-1)
        elif key == "tab":
            self._pick_command(palette.current())
        elif key == "escape":
            palette.close()
        else:
            return False
        return True

    def _pick_command(self, command: SlashCommand | None) -> None:
        """Put the chosen command in the prompt (with a space when it takes an argument)."""
        palette = self._palette()
        box = self._main(PromptBox)
        if command is None:
            return
        filled = command.name + (" " if command.takes_argument else "")
        self._palette_hidden_for = filled
        box.text = filled
        box.move_cursor(box.document.end)
        if palette is not None:
            palette.close()
        box.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if isinstance(event.option_list, CommandPalette):
            event.stop()
            self._pick_command(next((c for c in COMMANDS if c.name == event.option.id), None))

    async def on_prompt_box_submitted(self, message: PromptBox.Submitted) -> None:
        text = message.text.strip()
        box = self._main(PromptBox)
        palette = self._palette()
        if palette is not None and palette.is_open:
            chosen = palette.current()
            if chosen is not None and chosen.name != text:
                self._pick_command(chosen)  # first Enter picks; the next one runs it
                return
            palette.close()
        if not text:
            return
        if text.startswith("/"):
            box.clear()
            await self._command(text)
            return
        if self._busy:
            await self._notice("Still working. Press Esc to stop the current request first.")
            return
        box.clear()
        self._start_turn(text)

    async def _jobs_command(self, arg: str) -> None:
        if self.jobs is None:
            await self._notice("background jobs are not available", "info")
        elif arg.startswith("stop "):
            target = arg[5:].strip()
            try:
                if self.agents is not None and target in {r.id for r in self.agents.list()}:
                    await self._notice(self.agents.stop(target), "info")
                else:
                    await self._notice(self.jobs.stop(target), "info")
            except JobError as exc:
                await self._notice(str(exc), "info")
        else:
            text = self.jobs.describe()
            if self.agents is not None and self.agents.list():
                text += "\nbackground agents:\n" + self.agents.describe()
            await self._notice(text + "\n(/jobs stop <id> stops one)", "info")

    def _sessions_text(self) -> str:
        from pcoder.cli import format_sessions

        if self.session is None:
            return "conversations are not being saved"
        return format_sessions(self.session.store.list_sessions(self.root), self.session.id)

    async def _resume_command(self, arg: str) -> None:
        from pcoder.cli import pick_session

        if self._busy:
            await self._notice("Stop the current request first (Esc).")
            return
        if self.session is None:
            await self._notice("conversations are not being saved", "info")
            return
        chosen = pick_session(self.session.store.list_sessions(self.root), arg)
        loaded = self.session.store.load(self.root, chosen) if chosen else None
        if loaded is None:
            await self._notice("no such saved conversation (try /sessions)", "info")
            return
        await self._load_session(loaded)

    async def _load_session(self, loaded: LoadedSession) -> None:
        self.loop.load_messages(loaded.messages)
        self.loop.usage_total = {**ZERO_USAGE, **loaded.usage}
        self.session.id = loaded.id  # type: ignore[union-attr]
        if loaded.mode == "plan":
            self.loop.enter_plan_mode()
        else:
            self.loop.leave_plan_mode()
        self._reply, self._reply_buf = None, ""
        await self.transcript.remove_children()
        self.plain_log.clear()
        await self._redraw_history(loaded.messages)
        self._refresh_status()

    async def _redraw_history(self, messages: list[dict[str, Any]], limit: int = 80) -> None:
        """Show a resumed conversation: your requests, the replies, and the tool calls."""
        body = [m for m in messages if m.get("role") != "system"]
        if len(body) > limit:
            await self._notice(f"({len(body) - limit} earlier messages not shown)", "info")
            body = body[-limit:]
        for m in body:
            role, content = m.get("role"), m.get("content")
            if role == "user" and isinstance(content, str):
                text = "\n".join(ln for ln in content.splitlines() if not ln.startswith("[PLAN MODE:"))
                await self._append(Static(Text("› " + text), classes="user"), "> " + text)
            elif role == "assistant":
                if isinstance(content, str) and content.strip():
                    await self._append(Vertical(*assistant_widgets(content), classes="assistant-group"),
                                       content)
                for call in m.get("tool_calls") or []:
                    fn = call.get("function", {})
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        args = {}
                    line = f"> {fn.get('name')} {self._arg_preview(args if isinstance(args, dict) else {})}"
                    await self._append(Static(Text(line, style="dim"), classes="tool"), line)
        await self._notice(f"resumed a conversation with {len(messages)} messages", "info")

    async def _plan_command(self, request: str) -> None:
        if self._busy:
            await self._notice("Stop the current request first (Esc).")
        elif not request:  # plain /plan switches plan mode on or off
            if self.loop.mode == "plan":
                self.loop.leave_plan_mode()
                await self._notice("plan mode off: changes are allowed again", "info")
            else:
                self.loop.enter_plan_mode()
                await self._notice("plan mode on: I will investigate and propose a plan before "
                                   "changing anything", "info")
        else:
            self.loop.enter_plan_mode()
            self._start_turn(request)
        self._refresh_status()

    async def _review_plan(self, plan: str) -> str | None:
        """Ask the user about the plan. Returns the follow-up request if it was approved."""
        if bool(await self._ask_modal(PlanScreen(plan), False)):
            self.loop.approve_plan()
            await self._notice("plan approved; carrying it out", "info")
            return APPROVED_TEXT
        self.loop.reject_plan()
        await self._notice("plan not approved. Still in plan mode: say what to change, or "
                           "type /plan to leave plan mode.", "info")
        return None

    async def _command(self, line: str) -> None:
        stripped = line.strip()
        if stripped.lower() == "/plan" or stripped.lower().startswith("/plan "):
            await self._plan_command(stripped[5:].strip())
            return
        cmd = line.strip().lower()
        if cmd == "/log":
            await self._notice(tail(), "info")
            return
        if cmd == "/mcp":
            lines = self.mcp_status() if self.mcp_status else ["no MCP servers configured"]
            await self._notice("\n".join(lines), "info")
            return
        if cmd == "/lsp":
            status = self.lsp_status() if self.lsp_status else "none"
            await self._notice("language servers:\n" + status, "info")
            return
        if cmd == "/jobs" or cmd.startswith("/jobs "):
            await self._jobs_command(cmd[5:].strip())
            return
        if cmd == "/resume" or cmd.startswith("/resume "):
            await self._resume_command(stripped[7:].strip())
            return
        if cmd in ("/exit", "/quit"):
            self.exit()
        elif cmd == "/help":
            await self._notice(HELP_TEXT, "info")
        elif cmd == "/clear":
            await self.transcript.remove_children()
            self.plain_log.clear()
        elif cmd == "/status":
            await self._notice(self.status_text(), "info")
        elif cmd == "/copy":
            if self._last_reply:
                self.copy_text(self._last_reply)
                await self._notice(f"copied the last reply ({len(self._last_reply)} characters)",
                                   "info")
            else:
                await self._notice("nothing to copy yet", "info")
        elif cmd == "/budget":
            month = self._ledger.spent_this_month() if self._ledger else 0
            month_usd = self._ledger.dollars_this_month() if self._ledger else 0.0
            await self._notice(
                f"session {self.loop.total_tokens():,} of {self.session_budget:,} tokens · "
                f"today {self._today:,} of {self.daily_budget:,} (${self._today_usd:.4f}) · "
                f"this month {month:,} (${month_usd:.4f})", "info")
        elif cmd == "/budget reset":
            self.loop.reset_budget()
            self._save()
            await self._notice("session token counter reset", "info")
        elif cmd == "/reset":
            if self._busy:
                await self._notice("Stop the current request first (Esc).")
                return
            self.loop.reset()
            self.loop.leave_plan_mode()
            if self.session is not None:
                self.session.start_new()  # the old conversation stays saved
            await self.transcript.remove_children()
            self.plain_log.clear()
            await self._notice("started a new conversation (the old one stays saved)", "info")
        elif cmd == "/sessions":
            await self._notice(self._sessions_text(), "info")
        else:
            await self._notice(f"unknown command: {line}. Type /help.")

    # ----- running a request ----------------------------------------------

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        try:
            box = self._main(PromptBox)
        except (NoMatches, IndexError):
            return
        box.set_class(busy, "busy")
        box.border_subtitle = (" working · Esc to stop " if busy
                               else " Enter send · Ctrl+J new line · / commands ")

    def _start_turn(self, text: str) -> None:
        self._set_busy(True)
        self._cancel.clear()
        process.CANCEL.clear()
        self._cancel_presses = 0
        self._worker = self.run_worker(self._run_turn(text), exclusive=True, name="turn")

    async def _run_turn(self, text: str) -> None:
        self._scroll_to_latest()  # your own message always brings you back to the bottom
        if any(w.has_class("user") for w in self.transcript.children):
            await self.transcript.mount(Rule(classes="turn-rule"))  # a thin divider between turns
        await self._append(Static(Text("› " + text), classes="user"), "> " + text)
        run_after: str | None = None
        self._thinking = "Thinking"
        self._turn_text_seen = False
        self._refresh_activity()
        try:
            async for ev in self.loop.run(text, cancellation=self._cancel):
                await self._handle(ev)
            if self.loop.pending_plan:
                run_after = await self._review_plan(self.loop.pending_plan)
        except asyncio.CancelledError:
            self._close_assistant_nowait()
            self.plain_log.append("[stopped]")
            raise
        except Exception as exc:  # noqa: BLE001 - never let a bug kill the UI
            await self._finish_assistant()
            await self._notice(f"unexpected error: {type(exc).__name__}: {exc}", "error")
        finally:
            self._close_assistant_nowait()
            self._save()
            self._worker = None
            self._running_tools.clear()
            self._thinking = self._waiting = ""
            self._set_busy(False)
            self._refresh_activity()
            self._refresh_today()
            self._refresh_status()
            if run_after:
                self.call_later(self._start_turn, run_after)  # runs once this worker has ended

    def _save(self) -> None:
        if self.session is not None:
            self.session.save(self.loop.messages, self.loop.usage_total, self.loop.mode)

    async def _start_runtime(self) -> None:
        try:
            for line in await self.runtime_start():  # type: ignore[misc]
                await self._notice(line, "info")
        except Exception as exc:  # noqa: BLE001 - a broken server must never take the app down
            await self._notice(f"startup problem: {type(exc).__name__}: {exc}", "error")

    async def on_unmount(self) -> None:
        for closer in self.closers:
            with contextlib.suppress(Exception):  # shutting down: one failure must not block the rest
                closer()
        for async_closer in self.async_closers:
            with contextlib.suppress(Exception):
                await async_closer()

    def _close_assistant_nowait(self) -> None:
        """End the streaming reply without awaiting anything (safe while the worker is cancelled).
        The text is already on screen; the last few characters are filled in a moment later."""
        reply, buf = self._reply, self._reply_buf
        self._reply, self._reply_buf = None, ""
        if reply is None:
            return
        self.plain_log.append(buf)
        self._last_reply = buf
        self.call_later(self._final_feed, reply, buf)

    async def _final_feed(self, reply: StreamingReply, buf: str) -> None:
        with contextlib.suppress(Exception):  # the screen may have been cleared meanwhile
            async with self._feed_lock:
                await reply.feed(buf, final=True)

    async def _finish_assistant(self) -> None:
        """End the streaming reply: the same widgets, rendered one last time with nothing pending."""
        reply, buf = self._reply, self._reply_buf
        self._reply, self._reply_buf = None, ""
        if reply is None:
            return
        if buf.strip():
            self.plain_log.append(buf)
            self._last_reply = buf
            await self._final_feed(reply, buf)
        else:
            with contextlib.suppress(Exception):
                await reply.remove()

    def _schedule_flush(self) -> None:
        if not self._flush_pending:
            self._flush_pending = True
            self.set_timer(RENDER_INTERVAL, self._flush_reply)

    async def _flush_reply(self) -> None:
        """Show what has arrived so far, even if the model then pauses (no waiting for the next token)."""
        self._flush_pending = False
        reply = self._reply
        if reply is None:
            return
        follow = self._following()
        with contextlib.suppress(Exception):
            async with self._feed_lock:
                await reply.feed(self._reply_buf)
        if follow:
            self.call_after_refresh(self.transcript.scroll_end, animate=False)

    async def _handle(self, ev: Mapping[str, Any]) -> None:
        kind = ev["type"]
        if kind == "token":
            if self._reply is None:
                self._reply, self._reply_buf = StreamingReply(), ""
                follow = self._following()
                await self.transcript.mount(self._reply)
                if follow:
                    self.transcript.scroll_end(animate=False)
            self._reply_buf += ev["text"]
            self._turn_text_seen = True
            if self._thinking:
                self._thinking = ""
                self._refresh_activity()
            self._schedule_flush()
        elif kind == "reasoning":
            if not self._reply_buf and self._thinking != "Reasoning":
                self._thinking = "Reasoning"
                self._refresh_activity()
        elif kind == "status":
            self._thinking = str(ev["text"])
            self._refresh_activity()
        elif kind == "step_start":
            if not self._running_tools:
                self._thinking = "Thinking"
                self._refresh_activity()
        elif kind == "tool_start":
            await self._finish_assistant()
            await self._tool_started(ev["id"], ev["name"], ev["args"])
        elif kind == "tool_output":
            self._tool_outputs[ev["id"]] = ev["text"][:MAX_TOOL_OUTPUT_KEPT]
        elif kind == "tool_end":
            await self._tool_ended(ev["id"], ev["name"], bool(ev["ok"]))
        elif kind == "retry":
            self._thinking = f"Retrying ({ev['attempt']}): {ev['reason'][:60]}"
            self._refresh_activity()
            await self._notice(f"retrying ({ev['attempt']}): {ev['reason']}")
        elif kind == "recovery":
            self._thinking = str(ev["reason"])[:80].capitalize()
            self._refresh_activity()
            await self._notice(ev["reason"], "info")
        elif kind == "error":
            await self._finish_assistant()
            await self._notice(f"error: {ev['message']}", "error")
        elif kind == "plan_ready":
            await self._finish_assistant()
            await self._append(Static(render_markdown("**Plan**\n\n" + ev["plan"]), classes="assistant"),
                               "Plan:\n" + ev["plan"])
        elif kind == "usage":
            self._refresh_today()
        elif kind == "done":
            self._running_tools.clear()
            self._thinking = ""
            self._refresh_activity()
            await self._finish_assistant()
            if ev["stop_reason"] == "cancelled":
                await self._notice("stopped", "notice")
            elif ev["stop_reason"] == "end_turn" and not self._turn_text_seen:
                # The model answered with nothing (even after the automatic retries). Say so,
                # instead of leaving the screen blank.
                await self._notice("The model sent an empty reply. Send your message again; if it keeps "
                                   "happening, switch model with PCODER_MODEL in .env.", "error")
            elif ev["stop_reason"] not in ("end_turn", "plan_ready"):
                await self._notice(f"stopped: {ev['stop_reason']} after {ev['steps']} steps")
        if kind not in ("token", "reasoning", "tool_output"):
            self._refresh_status()

    @staticmethod
    def _shell_label(name: str, args: dict[str, Any]) -> str:
        if name in ("run_shell", "run_background"):
            return str(args.get("command", "")).strip()
        extras = [str(args[k]) for k in ("target", "runner") if args.get(k)]
        return " ".join([name, *extras])

    async def _tool_started(self, tool_id: str, name: str, args: dict[str, Any]) -> None:
        self._tool_info[tool_id] = (name, args)
        running, done = describe_tool(name, args)
        self._running_tools[tool_id] = running
        self._thinking = ""
        self._refresh_activity()
        if name in SHELL_TOOLS and self.show_shell_logs:
            label = self._shell_label(name, args)
            block = ShellBlock(label)
            self._shell_blocks[tool_id] = (block, time.monotonic())
            await self._append(block, f"$ {label}")
            return
        line = ToolLine(running, done)
        self._tool_widgets[tool_id] = line
        await self._append(line, f"> {name} {self._arg_preview(args)}")
        path = args.get("path")
        if name in EDIT_TOOLS and isinstance(path, str):
            # The file as it is before the tool runs, so the change can be shown as a real diff.
            before = await asyncio.to_thread(snapshot_file, self.root, path)
            self._edit_snapshots[tool_id] = (path, before)

    async def _tool_ended(self, tool_id: str, name: str, ok: bool) -> None:
        output = self._tool_outputs.pop(tool_id, "")
        _name, args = self._tool_info.pop(tool_id, (name, {}))
        self._running_tools.pop(tool_id, None)
        if not self._running_tools:
            self._thinking = "Thinking"  # the model reads the result next
        self._refresh_activity()
        shell = self._shell_blocks.pop(tool_id, None)
        if shell is not None:
            block, started = shell
            block.finish(ok, output, time.monotonic() - started)
            self.plain_log.append(f"  -> {'ok' if block.state == 'ok' else 'failed'}")
            return
        tool_line = self._tool_widgets.pop(tool_id, None)
        if tool_line is not None:
            head = strip_untrusted(output).strip().split("\n")[0] if output.strip() else ""
            tool_line.finish(ok, head[:70] if not ok and head.lower().startswith("error") else "")
        if not ok:
            self._edit_snapshots.pop(tool_id, None)
            return
        snapshot = self._edit_snapshots.pop(tool_id, None)
        if snapshot is not None:
            path, before = snapshot
            after = await asyncio.to_thread(snapshot_file, self.root, path)
            if after is not None and after != before:
                rows = await asyncio.to_thread(build_diff, before, after)
                if rows:
                    await self._append(DiffBlock(rows, path=path, new_text=after))
        elif name == "read_file":
            parsed = parse_numbered_output(strip_untrusted(output))
            read_path = args.get("path")
            if parsed and isinstance(read_path, str):
                first, lines = parsed
                await self._append(CodeBlock("\n".join(lines), path=read_path, start=first,
                                             collapsed=True, collapsible=True,
                                             max_rows=READ_PREVIEW_ROWS))

    @staticmethod
    def _arg_preview(args: dict[str, Any]) -> str:
        parts = []
        for key, value in args.items():
            shown = str(value).replace("\n", "\\n")
            if len(shown) > ARG_PREVIEW:
                shown = shown[:ARG_PREVIEW] + "..."
            parts.append(f"{key}={shown}")
        return "  ".join(parts)

    # ----- stopping -------------------------------------------------------

    def action_cancel(self) -> None:
        if not self._busy:
            return
        now = time.monotonic()
        if self._cancel_presses and now - self._last_cancel < 4 and self._worker is not None:
            self._worker.cancel()  # second press: stop immediately, even mid-step
        self._cancel_presses += 1
        self._last_cancel = now
        self._cancel.set()
        process.CANCEL.set()
        if self._modal is not None:
            self._modal.dismiss(False if isinstance(self._modal, ApprovalScreen) else "")
        self.call_later(self._notice, "stopping... (press Esc again to force)", "notice")

    def _selected_text(self) -> str:
        box = self._main(PromptBox)
        if box.selected_text:
            return box.selected_text
        return self.screen.get_selected_text() or ""

    def copy_text(self, text: str) -> None:
        """Copy to the clipboard: terminal clipboard sequence, plus clip.exe on Windows for
        consoles that ignore it."""
        self.copy_to_clipboard(text)
        write_clipboard(text)

    def action_cancel_or_quit(self) -> None:
        selected = self._selected_text()
        if selected:  # Ctrl+C copies when text is selected, like everywhere else
            self.copy_text(selected)
            self.call_later(self._notice, f"copied {len(selected)} characters", "info")
            return
        if self._busy:
            self.action_cancel()
            return
        now = time.monotonic()
        if now - self._quit_armed < 2:
            self.exit()
            return
        self._quit_armed = now
        self.call_later(self._notice, "Press Ctrl+C again to exit (or type /exit).", "info")

    # ----- dialogs used by tools ------------------------------------------

    async def _ask_modal(self, screen: ModalScreen[Any], default: Any) -> Any:
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        def done(result: Any) -> None:
            self._modal = None
            if not future.done():
                future.set_result(default if result is None else result)

        self._modal = screen
        self.push_screen(screen, done)
        try:
            return await future
        finally:
            if not future.done() and self._modal is screen:
                screen.dismiss(default)
            self._modal = None

    async def approve(self, command: str, tier: str, reason: str) -> bool:
        self._waiting = "Waiting for your approval"
        self._refresh_activity()
        try:
            return bool(await self._ask_modal(ApprovalScreen(command, tier, reason), False))
        finally:
            self._waiting = ""
            self._refresh_activity()

    async def ask(self, question: str, options: list[str]) -> str:
        self._waiting = "Waiting for your answer"
        self._refresh_activity()
        try:
            answer = await self._ask_modal(AskScreen(question, options), "")
        finally:
            self._waiting = ""
            self._refresh_activity()
        return answer or "(the user gave no answer; make a reasonable choice and say so)"


def run_tui(app: PcoderApp) -> int:
    app.run()
    return 0
