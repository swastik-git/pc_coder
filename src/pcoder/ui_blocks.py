"""Visual building blocks for the full-screen app: code blocks with a real line-number gutter,
git-style diffs, shell activity logs, and the active-agents panel.

Everything here is plain data plus small Textual widgets, so it can be tested without a terminal.
Colours target a dark terminal; text stays selectable except the line-number gutters, so copying
code never picks up the numbers.
"""

from __future__ import annotations

import contextlib
import difflib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text
from textual import events
from textual.containers import Horizontal, HorizontalScroll, Vertical
from textual.widget import Widget
from textual.widgets import Static

from pcoder.mdrender import render_markdown

SYNTAX_THEME = "github-dark"
GUTTER = "#6e7681"
ADD_BG, DEL_BG = "#12301f", "#34171b"
ADD_FG, DEL_FG = "#3fb950", "#f85149"
MAX_CODE_ROWS = 400  # plain code blocks show at most this many lines (copy still takes all)
MAX_DIFF_ROWS = 60
DIFF_CONTEXT = 3
MAX_DIFF_INPUT_LINES = 20_000
MAX_SNAPSHOT_BYTES = 2_000_000
SHELL_TAIL = 4
SHELL_TAIL_FAILED = 10
SHELL_FULL_CAP = 80
SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

LANGUAGES = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "jsx", ".ts": "typescript", ".mts": "typescript", ".tsx": "tsx", ".go": "go", ".rs": "rust",
    ".java": "java", ".kt": "kotlin", ".cs": "csharp", ".rb": "ruby", ".php": "php", ".c": "c",
    ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp", ".swift": "swift", ".sh": "bash",
    ".bash": "bash", ".zsh": "bash", ".ps1": "powershell", ".bat": "batch", ".cmd": "batch",
    ".json": "json", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".md": "markdown",
    ".html": "html", ".css": "css", ".scss": "scss", ".sql": "sql", ".xml": "xml", ".ini": "ini",
    ".lua": "lua", ".dart": "dart", ".ex": "elixir", ".exs": "elixir", ".mod": "text", ".txt": "text",
}
_FENCE_OPEN = re.compile(r"^(\s*)(`{3,}|~{3,})\s*(.*?)\s*$")
_NUMBERED = re.compile(r"^\s*(\d+)\t(.*)$")
_UNTRUSTED = re.compile(r'^<untrusted_content source="[^"]*">\n?(.*?)\n?</untrusted_content>\s*$', re.DOTALL)


def language_for(path_or_name: str) -> str:
    name = path_or_name.lower()
    ext = Path(name).suffix
    return LANGUAGES.get(ext) or {"makefile": "make", "dockerfile": "docker"}.get(Path(name).name, "text")


def strip_untrusted(text: str) -> str:
    """Tool results from files, commands and the web are wrapped for the model; show the content."""
    match = _UNTRUSTED.match(text.strip())
    return match.group(1) if match else text


# ----- syntax highlighting -----------------------------------------------------------------


def _plain_style(style: Style | str) -> Style:
    parsed = Style.parse(style) if isinstance(style, str) else style
    return Style(color=parsed.color, bold=parsed.bold, italic=parsed.italic, underline=parsed.underline)


def highlight_lines(code: str, lang: str) -> list[Text]:
    """One highlighted Text per source line, with no background colour (the terminal's shows)."""
    lines = code.split("\n")
    try:
        highlighted = Syntax(code, lang or "text", theme=SYNTAX_THEME).highlight(code)
    except Exception:  # noqa: BLE001 - an unknown language or lexer bug must never break the screen
        return [Text(line.expandtabs(4)) for line in lines]
    plain = Text(highlighted.plain)
    for span in highlighted.spans:
        plain.stylize(_plain_style(span.style), span.start, span.end)
    out = list(plain.split("\n", allow_blank=True))
    if len(out) < len(lines):
        out += [Text("")] * (len(lines) - len(out))
    result = out[:len(lines)]
    for line in result:
        line.expand_tabs(4)
    return result


# ----- fenced code in model replies --------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    kind: str  # "prose" or "code"
    text: str
    lang: str = ""
    path: str | None = None
    start: int = 1


def parse_fence_info(info: str) -> tuple[str, str | None, int]:
    """'go src/a.go:42', 'python title="a.py"', 'ts path=a.ts:7-9', 'py' -> (lang, path, first line)."""
    lang, path, start = "", None, 1
    for token in info.replace("title=", " ").replace("path=", " ").replace("file=", " ").replace('"', " ").split():
        ranged = re.fullmatch(r"(.+?):(\d+)(?:-\d+)?", token)
        if ranged and ("." in ranged.group(1) or "/" in ranged.group(1)):
            path, start = ranged.group(1), int(ranged.group(2))
        elif ("." in token or "/" in token or "\\" in token) and path is None:
            path = token
        elif not lang:
            lang = token.strip("{}").lower()
    if path and not lang:
        lang = language_for(path)
    return lang, path, start


def split_fences(text: str) -> list[Segment]:
    """Split reply text into prose and fenced code. An unclosed fence runs to the end."""
    segments: list[Segment] = []
    prose: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        match = _FENCE_OPEN.match(lines[i])
        if not match:
            prose.append(lines[i])
            i += 1
            continue
        if prose and "".join(prose).strip():
            segments.append(Segment("prose", "\n".join(prose).strip("\n")))
        prose = []
        fence = match.group(2)
        lang, path, start = parse_fence_info(match.group(3))
        body: list[str] = []
        i += 1
        while i < len(lines) and not re.match(rf"^\s*{re.escape(fence[0])}{{{len(fence)},}}\s*$", lines[i]):
            body.append(lines[i])
            i += 1
        i += 1  # the closing fence
        segments.append(Segment("code", "\n".join(body), lang, path, start))
    if prose and "".join(prose).strip():
        segments.append(Segment("prose", "\n".join(prose).strip("\n")))
    return segments


# ----- diffs -------------------------------------------------------------------------------


@dataclass(frozen=True)
class DiffRow:
    number: int | None  # the line's real number: new file for context and additions, old for removals
    marker: str  # " ", "+", "-" or "~" for a gap between hunks
    text: str


def build_diff(old: str | None, new: str, context: int = DIFF_CONTEXT) -> list[DiffRow]:
    """Git-style rows with real line numbers. old=None means a new file (everything is added)."""
    old_lines = [] if old is None else old.split("\n")
    new_lines = new.split("\n")
    if old is not None and old.endswith("\n"):
        old_lines.pop()
    if new.endswith("\n"):
        new_lines.pop()
    if len(old_lines) + len(new_lines) > MAX_DIFF_INPUT_LINES:
        return [DiffRow(None, "~", f"file too large to diff ({len(new_lines)} lines)")]
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    rows: list[DiffRow] = []
    for group in matcher.get_grouped_opcodes(context):
        if rows:
            rows.append(DiffRow(None, "~", ""))
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                rows += [DiffRow(j1 + k + 1, " ", new_lines[j1 + k]) for k in range(j2 - j1)]
                continue
            rows += [DiffRow(i1 + k + 1, "-", old_lines[i1 + k]) for k in range(i2 - i1)]
            rows += [DiffRow(j1 + k + 1, "+", new_lines[j1 + k]) for k in range(j2 - j1)]
    return rows


def diff_stats(rows: list[DiffRow]) -> tuple[int, int]:
    return sum(r.marker == "+" for r in rows), sum(r.marker == "-" for r in rows)


def snapshot_file(root: Path, path: str) -> str | None:
    """The file's text now, or None when it does not exist, is too big or is not text."""
    from pcoder.tools.workspace import Workspace, WorkspaceError

    try:
        target = Workspace(root).resolve(path)
        if not target.is_file() or target.stat().st_size > MAX_SNAPSHOT_BYTES:
            return None
        return target.read_bytes().decode("utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError, WorkspaceError):
        return None


def parse_numbered_output(output: str) -> tuple[int, list[str]] | None:
    """read_file output ('   42<TAB>code' lines) -> (first line number, lines)."""
    rows = [_NUMBERED.match(line) for line in output.split("\n")]
    numbered = [m for m in rows if m]
    if not numbered:
        return None
    first = int(numbered[0].group(1))
    lines, expected = [], first
    for m in numbered:
        if int(m.group(1)) != expected:
            break  # a footer or a second block; stop at the first gap
        lines.append(m.group(2))
        expected += 1
    return first, lines


# ----- widgets -----------------------------------------------------------------------------


class CopyButton(Static):
    """A small clickable label that copies text to the clipboard."""

    def __init__(self, get_text: Callable[[], str]) -> None:
        super().__init__("⧉ copy", classes="copy-button")
        self._get_text = get_text

    async def on_click(self, event: events.Click) -> None:
        event.stop()
        text = self._get_text()
        copier = getattr(self.app, "copy_text", None) or self.app.copy_to_clipboard
        copier(text)
        self.update("✓ copied")
        self.set_timer(1.5, lambda: self.update("⧉ copy"))


class GutterStatic(Static):
    ALLOW_SELECT = False  # copying code must not pick up the line numbers


def _header(path: str | None, lang: str, extra: str, get_text: Callable[[], str],
            toggle: Callable[[], None] | None = None, collapsed: bool = False) -> Horizontal:
    arrow = ("▸ " if collapsed else "▾ ") if toggle else ""
    label = Text.assemble((arrow, "dim"), (path or "code", "bold"), (f"  {extra}" if extra else "", "dim"))
    title = _ClickLabel(label, toggle, classes="block-path")
    badge = Static(Text(f" {lang or 'text'} ", style="dim reverse"), classes="block-lang")
    return Horizontal(title, badge, CopyButton(get_text), classes="block-header")


class _ClickLabel(Static):
    def __init__(self, content: Text, on_click: Callable[[], None] | None, **kw: Any) -> None:
        super().__init__(content, **kw)
        self._handler = on_click

    async def on_click(self, event: events.Click) -> None:
        if self._handler is not None:
            event.stop()
            self._handler()


class CodeBlock(Vertical):
    """Code with a header (path, language, copy) and a gutter of real line numbers. Can be
    updated while the code is still being written (set_code)."""

    def __init__(self, code: str, *, lang: str = "", path: str | None = None, start: int = 1,
                 collapsed: bool = False, collapsible: bool = False, note: str = "",
                 max_rows: int = MAX_CODE_ROWS) -> None:
        super().__init__(classes="code-block")
        self._max_rows = max_rows
        self.code = code
        self.lang = lang or (language_for(path) if path else "text")
        self.path = path
        self.start = start
        self.collapsed = collapsed and collapsible
        self._collapsible = collapsible
        self._note = note
        self._body: Horizontal | None = None
        self._gutter = GutterStatic(classes="gutter")
        self._code = Static(classes="code-text")
        self._hl_key: tuple[str, str] | None = None  # (language, all lines but the last)
        self._hl_lines: list[Text] = []

    def lines(self) -> list[str]:
        return self.code.split("\n")

    def _label_text(self) -> Text:
        end = self.start + len(self.lines()) - 1
        extra = self._note or (f"L{self.start}-{end}" if self.start != 1 or self._collapsible else "")
        arrow = (("▸ " if self.collapsed else "▾ ") if self._collapsible else "")
        return Text.assemble((arrow, "dim"), (self.path or "code", "bold"),
                             (f"  {extra}" if extra else "", "dim"))

    def _texts(self) -> tuple[Text, Text]:
        shown = self.lines()[:self._max_rows]
        width = len(str(self.start + len(shown) - 1))
        gutter = Text("\n".join(f"{self.start + i:>{width}}" for i in range(len(shown))), style=GUTTER)
        code = Text("\n").join(self._highlight(shown))
        code.no_wrap = True
        more = len(self.lines()) - len(shown)
        if more > 0:
            gutter.append("\n" + " " * width)
            code.append(f"\n… {more} more lines (copy takes all of them)", style="dim")
        return gutter, code

    def _highlight(self, shown: list[str]) -> list[Text]:
        """While code streams in, only its last (unfinished) line changes between updates: reuse
        the highlighting of the lines above it until a new line is completed."""
        head = "\n".join(shown[:-1])
        if self._hl_key == (self.lang, head) and shown:
            return [*self._hl_lines, *highlight_lines(shown[-1], self.lang)]
        lines = highlight_lines("\n".join(shown), self.lang)
        self._hl_key, self._hl_lines = (self.lang, head), lines[:-1] if shown else []
        return lines

    def compose(self):  # type: ignore[no-untyped-def]
        header = _header(self.path, self.lang, "", lambda: self.code,
                         self._toggle if self._collapsible else None, self.collapsed)
        yield header
        gutter, code = self._texts()
        self._gutter.update(gutter)
        self._code.update(code)
        self._body = Horizontal(self._gutter, HorizontalScroll(self._code, classes="code-scroll"),
                                classes="code-body")
        self._body.display = not self.collapsed
        yield self._body

    def on_mount(self) -> None:
        self._refresh_label()

    def _refresh_label(self) -> None:
        with contextlib.suppress(Exception):  # the widget may be mid-removal
            self.query_one(".block-path", Static).update(self._label_text())

    def set_code(self, code: str, lang: str | None = None, path: str | None = None,
                 start: int | None = None) -> None:
        """Replace the code (used while a reply is still streaming)."""
        if (code, lang, path, start) == (self.code, None, None, None):
            return
        self.code = code
        if start is not None:
            self.start = start
        if path is not None:
            self.path = path
        if lang:
            self.lang = lang
        gutter, rendered = self._texts()
        self._gutter.update(gutter)
        self._code.update(rendered)
        self._refresh_label()

    def _toggle(self) -> None:
        self.collapsed = not self.collapsed
        if self._body is not None:
            self._body.display = not self.collapsed
        self._refresh_label()


class DiffBlock(Vertical):
    """An edit shown like a git diff: real line numbers, + / - markers, green and red tints."""

    def __init__(self, rows: list[DiffRow], *, path: str, new_text: str, lang: str = "") -> None:
        super().__init__(classes="code-block diff-block")
        self.rows = rows
        self.path = path
        self.new_text = new_text
        self.lang = lang or language_for(path)

    def compose(self):  # type: ignore[no-untyped-def]
        added, removed = diff_stats(self.rows)
        stats = Text.assemble((f"+{added}", ADD_FG), ("  ", ""), (f"-{removed}", DEL_FG))
        yield _header(self.path, self.lang, "", lambda: self.new_text)
        yield Static(stats, classes="diff-stats")
        shown = self.rows[:MAX_DIFF_ROWS]
        code_rows = [r for r in shown if r.marker != "~"]
        highlighted = iter(highlight_lines("\n".join(r.text for r in code_rows), self.lang))
        numbers = [r.number for r in shown if r.number is not None]
        width = len(str(max(numbers))) if numbers else 1
        for row in shown:
            if row.marker == "~":
                yield Static(Text(row.text or "⋯", style="dim"), classes="diff-gap")
                continue
            kind = {"+": "add", "-": "del", " ": "ctx"}[row.marker]
            marker_style = {"+": ADD_FG, "-": DEL_FG, " ": GUTTER}[row.marker]
            gutter = Text.assemble((f"{row.number:>{width}} ", GUTTER), (row.marker, f"bold {marker_style}"))
            code = next(highlighted)
            if not code.plain:
                code = Text(" ")
            yield Horizontal(GutterStatic(gutter, classes="gutter"), Static(code, classes="code-text"),
                             classes=f"diff-row {kind}")
        if len(self.rows) > MAX_DIFF_ROWS:
            yield Static(Text(f"… {len(self.rows) - MAX_DIFF_ROWS} more changed lines", style="dim"),
                         classes="diff-gap")


class ShellBlock(Vertical):
    """A command and its output as a compact, muted activity log."""

    def __init__(self, command: str) -> None:
        super().__init__(classes="shell-block")
        self.command = command
        self.state = "running"  # running, ok, failed
        self.detail = ""
        self.lines: list[Text] = []
        self.expanded = False
        self._frame = 0
        self._head = Static(classes="shell-head")
        self._tail = Static(classes="shell-body")

    def compose(self):  # type: ignore[no-untyped-def]
        yield self._head
        yield self._tail
        self._paint()

    def on_mount(self) -> None:
        self._paint()

    def tick(self, frame: int) -> None:
        if self.state == "running":
            self._frame = frame
            self._paint()

    def finish(self, ok: bool, output: str, seconds: float) -> None:
        output = strip_untrusted(output)
        exit_code: int | None = None
        match = re.match(r"\[exit (-?\d+)\]\n?", output)
        if match:
            exit_code, output = int(match.group(1)), output[match.end():]
        failed = (not ok) or (exit_code not in (None, 0))
        self.state = "failed" if failed else "ok"
        bits = ([f"exit {exit_code}"] if exit_code is not None else []) + [f"{seconds:.1f}s"]
        self.detail = " · ".join(bits)
        self.lines = [Text.from_ansi(line) for line in output.rstrip("\n").split("\n")] if output.strip() else []
        self._paint()

    def on_click(self, event: events.Click) -> None:
        if self.state != "running" and len(self.lines) > self._tail_size():
            self.expanded = not self.expanded
            self._paint()

    def _tail_size(self) -> int:
        return SHELL_TAIL_FAILED if self.state == "failed" else SHELL_TAIL

    def _paint(self) -> None:
        icon, style = {"running": (SPINNER_FRAMES[self._frame % len(SPINNER_FRAMES)], "yellow"),
                       "ok": ("✓", "green"), "failed": ("✗", "bold red")}[self.state]
        head = Text(no_wrap=True, overflow="ellipsis")
        head.append(f"{icon} ", style=style)
        head.append("$ ", style="dim")
        head.append(self.command.replace("\n", " ⏎ "), style="bold" if self.state == "running" else "")
        if self.detail:
            head.append(f"   {self.detail}", style="dim")
        self._head.update(head)
        if self.state == "running" or not self.lines:
            self._tail.display = False
            return
        count = SHELL_FULL_CAP if self.expanded else self._tail_size()
        shown = self.lines[-count:]
        body = Text(no_wrap=True, overflow="ellipsis")
        hidden = len(self.lines) - len(shown)
        if hidden > 0:
            body.append(f"│ … {hidden} earlier lines (click to expand)\n", style="dim italic")
        elif self.expanded and len(self.lines) > self._tail_size():
            body.append("│ (click to collapse)\n", style="dim italic")
        for i, line in enumerate(shown):
            body.append("│ ", style="dim")
            body.append_text(line)
            if i < len(shown) - 1:
                body.append("\n")
        self._tail.update(body)
        self._tail.display = True


@dataclass
class AgentLine:
    id: str
    task: str
    status: str
    activity: str
    steps: int
    seconds: float


class AgentPanel(Static):
    """Shows background agents that are running: id, task, and the tool each is using now."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.display = False
        self.known: set[str] = set()

    def update_agents(self, lines: list[AgentLine], frame: int) -> list[AgentLine]:
        """Redraw. Returns the agents that finished since the last call (for a summary line)."""
        running = [a for a in lines if a.status == "running"]
        self.known |= {a.id for a in running}
        finished = [a for a in lines if a.status != "running" and a.id in self.known]
        self.known -= {a.id for a in finished}
        if not running:
            self.display = False
            return finished
        dot = "●" if (frame // 2) % 2 == 0 else "○"
        text = Text(no_wrap=True, overflow="ellipsis")
        text.append(f"Agents · {len(running)} running", style="dim")
        for agent in running:
            text.append("\n")
            text.append(f"{dot} ", style="bold cyan")
            text.append(f"{agent.id}  ", style="bold")
            text.append(_clip(agent.task, 40))
            if agent.activity:
                text.append("  → ", style="dim")
                text.append(_clip(agent.activity, 36), style="cyan")
            text.append(f"  · {agent.steps} steps · {agent.seconds:.0f}s", style="dim")
        self.update(text)
        self.display = True
        return finished


def _clip(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width - 1] + "…"


def summarise_agents(done: list[AgentLine]) -> str:
    names = ", ".join(f"{a.id} ({a.steps} steps)" for a in done)
    longest = max(a.seconds for a in done)
    noun = "agent" if len(done) == 1 else "agents"
    return f"✓ {len(done)} background {noun} finished in {longest:.0f}s: {names}"


class ProseView(Static):
    """Reply text rendered as Markdown. Selectable, and fast enough to update while streaming."""

    def __init__(self, text: str = "", *, streaming: bool = False) -> None:
        super().__init__(classes="assistant")
        self.source = text
        self._streaming = streaming
        self._done_source = ""  # finished paragraphs (before the last blank line) ...
        self._done_text = Text()  # ... and their rendering, reused while the rest streams
        self.update(self._markdown(text, streaming))
        self.display = bool(text.strip())

    def set_text(self, text: str, streaming: bool) -> None:
        if text == self.source and streaming == self._streaming:
            return
        self.source, self._streaming = text, streaming
        self.update(self._markdown(text, streaming))
        self.display = bool(text.strip())

    def _markdown(self, text: str, streaming: bool) -> Text:
        """While streaming, only the paragraph being written is rendered again; paragraphs that
        ended with a blank line render the same however the text continues, so they are cached.
        The final call renders the whole text once."""
        cut = text.rfind("\n\n") if streaming else -1
        if cut <= 0:
            return render_markdown(text, streaming=streaming)
        done, tail = text[:cut], text[cut + 2:]
        if done != self._done_source:
            self._done_source, self._done_text = done, render_markdown(done)
        out = self._done_text.copy()
        rendered_tail = render_markdown(tail, streaming=True)
        if rendered_tail.plain:
            out.append("\n\n")
            out.append_text(rendered_tail)
        return out


class StreamingReply(Vertical):
    """A reply that grows token by token. Each prose paragraph block and code block is its own
    widget; finished ones are never touched again and only the last one is re-rendered, so
    nothing jumps and no raw Markdown symbols show. Nothing is removed or swapped at the end."""

    def __init__(self) -> None:
        super().__init__(classes="assistant-group")
        self._parts: list[tuple[str, Widget]] = []  # (kind, widget) per segment

    async def feed(self, text: str, final: bool = False) -> None:
        segments = split_fences(text)
        last = len(segments) - 1
        for index, segment in enumerate(segments):
            live = index == last and not final
            if index < len(self._parts) and self._parts[index][0] != segment.kind:
                break  # the structure changed under us (should not happen); keep what is there
            if segment.kind == "prose":
                if index >= len(self._parts):
                    widget = ProseView(segment.text, streaming=live)
                    self._parts.append(("prose", widget))
                    await self.mount(widget)
                else:
                    self._parts[index][1].set_text(segment.text, live)  # type: ignore[attr-defined]
            elif index >= len(self._parts):
                block = CodeBlock(segment.text, lang=segment.lang, path=segment.path, start=segment.start)
                self._parts.append(("code", block))
                await self.mount(block)
            else:
                self._parts[index][1].set_code(  # type: ignore[attr-defined]
                    segment.text, segment.lang or None, segment.path, segment.start)

    def has_content(self) -> bool:
        return bool(self._parts)


# ----- progress lines ----------------------------------------------------------------------


def _short(value: object, width: int = 60) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= width else text[:width - 1] + "…"


def describe_tool(name: str, args: dict[str, Any]) -> tuple[str, str]:
    """A short human sentence for a tool call: (while it runs, once it is done)."""
    path = _short(args.get("path") or args.get("source") or "", 70)
    query = _short(args.get("query") or args.get("pattern") or args.get("name") or "", 50)
    lines = ""
    if args.get("start_line"):
        lines = f" L{args['start_line']}" + (f"-{args['end_line']}" if args.get("end_line") else "")
    table: dict[str, tuple[str, str]] = {
        "read_file": (f"Reading {path}{lines}", f"Read {path}{lines}"),
        "write_file": (f"Writing {path}", f"Wrote {path}"),
        "edit_file": (f"Editing {path}", f"Edited {path}"),
        "multi_edit": (f"Editing {path}", f"Edited {path}"),
        "move_file": (f"Moving {path} → {_short(args.get('destination', ''), 40)}", f"Moved {path}"),
        "delete_file": (f"Deleting {path}", f"Deleted {path}"),
        "list_dir": (f"Listing {path or '.'}", f"Listed {path or '.'}"),
        "find_files": (f"Finding files {query}", f"Found files {query}"),
        "search_content": (f"Searching for {query}", f"Searched for {query}"),
        "run_tests": (f"Running tests {_short(args.get('target', ''), 40)}".strip(), "Ran tests"),
        "run_lint": ("Running linters and type checks", "Ran linters"),
        "run_build": ("Building the project", "Built the project"),
        "project_info": ("Checking project setup", "Checked project setup"),
        "run_shell": (f"Running {_short(args.get('command', ''), 60)}", f"Ran {_short(args.get('command', ''), 60)}"),
        "run_background": (f"Starting {_short(args.get('command', ''), 60)} in the background",
                           f"Started {_short(args.get('command', ''), 50)}"),
        "git_status": ("Checking git status", "Checked git status"),
        "git_diff": (f"Reading the git diff {path}".strip(), "Read the git diff"),
        "git_log": ("Reading git history", "Read git history"),
        "git_blame": (f"Reading git blame for {path}", f"Read git blame for {path}"),
        "web_search": (f"Searching the web for {query}", f"Searched the web for {query}"),
        "web_fetch": (f"Fetching {_short(args.get('url', ''), 60)}", f"Fetched {_short(args.get('url', ''), 60)}"),
        "code_outline": (f"Outlining {path}", f"Outlined {path}"),
        "find_definition": (f"Finding the definition of {query}", f"Found the definition of {query}"),
        "find_references": (f"Finding references to {query}", f"Found references to {query}"),
        "search_symbols": (f"Searching symbols for {query}", f"Searched symbols for {query}"),
        "find_code": (f"Searching code for {query}", f"Searched code for {query}"),
        "related_files": (f"Finding files related to {path}", f"Found files related to {path}"),
        "project_map": ("Mapping the project", "Mapped the project"),
        "lsp": (f"Asking the language server ({args.get('action', 'query')}) {path}".strip(),
                f"Asked the language server ({args.get('action', 'query')}) {path}".strip()),
        "rename_symbol": (f"Renaming to {_short(args.get('new_name', ''), 30)}",
                          f"Renamed to {_short(args.get('new_name', ''), 30)}"),
        "read_document": (f"Reading document {path}", f"Read document {path}"),
        "analyze_image": (f"Looking at {path}", f"Looked at {path}"),
        "update_context": ("Saving a note to PCODER.md", "Saved a note to PCODER.md"),
        "todo_write": ("Updating the task list", "Updated the task list"),
        "todo_read": ("Reading the task list", "Read the task list"),
        "ask_user": ("Waiting for your answer", "Got your answer"),
        "dispatch_agent": (f"Researching: {_short(args.get('question', ''), 55)}", "Finished researching"),
        "dispatch_agent_background": (f"Starting a background helper: {_short(args.get('question', ''), 45)}",
                                      "Started a background helper"),
        "agent_status": ("Checking background helpers", "Checked background helpers"),
        "stop_agent": ("Stopping a background helper", "Stopped a background helper"),
        "recall_context": (f"Searching earlier conversation for {query}", "Searched earlier conversation"),
        "read_context_chunk": ("Reading archived conversation", "Read archived conversation"),
        "load_skill": (f"Loading skill {_short(args.get('name', ''), 30)}",
                       f"Loaded skill {_short(args.get('name', ''), 30)}"),
        "submit_plan": ("Writing the plan", "Wrote the plan"),
    }
    if name in table:
        running, done = table[name]
        return running or name, done or name
    pretty = name.replace("_", " ")
    return f"Running {pretty}", f"Ran {pretty}"


class ToolLine(Static):
    """One step of the agent's work: an animated spinner and what it is doing, then a badge and the
    time it took."""

    def __init__(self, running: str, done: str) -> None:
        super().__init__(classes="tool")
        self.running_text = running
        self.done_text = done
        self.state = "running"  # running, ok, failed
        self.seconds = 0.0
        self.note = ""
        self._started = time.monotonic()
        self._frame = 0

    def on_mount(self) -> None:
        self._paint()

    def tick(self, frame: int) -> None:
        if self.state == "running":
            self._frame = frame
            self._paint()

    def finish(self, ok: bool, note: str = "") -> None:
        self.seconds = time.monotonic() - self._started
        self.state = "ok" if ok else "failed"
        self.note = note
        self._paint()

    def _paint(self) -> None:
        text = Text(no_wrap=True, overflow="ellipsis")
        if self.state == "running":
            elapsed = time.monotonic() - self._started
            text.append(f"{SPINNER_FRAMES[self._frame % len(SPINNER_FRAMES)]} ", style="yellow")
            text.append(f"{self.running_text}…", style="bold")
            if elapsed >= 1:
                text.append(f"  {elapsed:.0f}s", style="dim")
        else:
            ok = self.state == "ok"
            text.append("✓ " if ok else "✗ ", style="green" if ok else "bold red")
            text.append(self.done_text if ok else self.done_text.replace("Ran ", "Failed: ", 1))
            text.append(f"  {self.seconds:.1f}s", style="dim")
            if self.note:
                text.append(f"  {self.note}", style="red dim")
        self.update(text)


class ActivityLine(Static):
    """One fixed row above the prompt that says what is happening right now (and for how long)."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.label = ""
        self._since = 0.0
        self._frame = 0

    def set_label(self, label: str) -> None:
        if label != self.label:
            self.label = label
            self._since = time.monotonic()
        self._paint()

    def clear(self) -> None:
        self.set_label("")

    def tick(self, frame: int) -> None:
        self._frame = frame
        if self.label:
            self._paint()

    def _paint(self) -> None:
        if not self.label:
            self.update("")
            return
        text = Text(no_wrap=True, overflow="ellipsis")
        text.append(f"{SPINNER_FRAMES[self._frame % len(SPINNER_FRAMES)]} ", style="yellow")
        text.append(self.label + "…", style="bold")
        text.append(f"  {time.monotonic() - self._since:.0f}s", style="dim")
        self.update(text)


def assistant_widgets(text: str) -> list[Widget]:
    """A finished reply (e.g. a resumed conversation): prose, and fenced code as CodeBlocks with
    real numbers when the fence is labelled."""
    widgets: list[Widget] = []
    for segment in split_fences(text):
        if segment.kind == "prose":
            widgets.append(ProseView(segment.text))
        else:
            widgets.append(CodeBlock(segment.text, lang=segment.lang, path=segment.path, start=segment.start))
    return widgets or [ProseView(text)]
