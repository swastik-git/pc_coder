"""A small, fast Markdown renderer for the terminal that is safe on half-written text.

Models stream Markdown token by token, so the text it renders is usually incomplete: an open
``**bold``, an unfinished ``[link](http://ex``, a lone ``#``. With ``streaming=True`` such pieces are
styled as if they were already closed (or held back) instead of showing raw ``**`` or ``]( `` symbols,
and the layout never changes when the closing characters arrive. The result is one rich ``Text``, so
it renders in a few milliseconds and the screen can select and copy it.

Supported: headings, **bold**, *italic*, ~~strike~~, `code`, [links](url), bullet and numbered
lists (nested by indentation), block quotes, rules, tables, and fenced code (shown plainly; the app
turns fences into proper code blocks before it gets here).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rich.style import Style
from rich.text import Text

HEADINGS = {
    1: Style(bold=True, underline=True, color="#79c0ff"),
    2: Style(bold=True, color="#79c0ff"),
    3: Style(bold=True, color="#d2a8ff"),
}
HEADING_DEFAULT = Style(bold=True, color="#a5d6ff")
CODE_STYLE = Style(color="#ffa657", bgcolor="#2b3340")
LINK_STYLE = Style(color="#58a6ff", underline=True)
QUOTE_STYLE = Style(color="#8b949e", italic=True)
MUTED = Style(color="#6e7681")
BULLETS = ("•", "◦", "▪")
RULE_WIDTH = 48
_ESCAPABLE = set("\\`*_{}[]()#+-.!~|>")

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_HEADING_EMPTY = re.compile(r"^ {0,3}#{1,6}[ \t]*$")
_RULE = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_RULE_PARTIAL = re.compile(r"^ {0,3}[-*_=]{1,2}[ \t]*$")
_LIST = re.compile(r"^(\s*)([-*+]|\d{1,3}[.)])[ \t]+(.*)$")
_LIST_EMPTY = re.compile(r"^(\s*)([-*+]|\d{1,3}[.)])[ \t]*$")
_QUOTE = re.compile(r"^\s{0,3}>[ \t]?(.*)$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
_LINK_PARTIAL = re.compile(r"\[([^\]\n]*)\](?:\([^)\n]*)?$")
_BRACKET_PARTIAL = re.compile(r"\[([^\]\n]*)$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


@dataclass
class _Mark:
    text: str  # "**", "__", "~~", "*" or "_"
    can_open: bool
    can_close: bool
    role: str = "literal"  # "open", "close", "pending" or "literal"


def _flags(active: list[str]) -> Style:
    return Style(bold=any(m in ("**", "__") for m in active) or None,
                 italic=any(m in ("*", "_") for m in active) or None,
                 strike=any(m == "~~" for m in active) or None)


def _scan(text: str, streaming: bool) -> list[tuple]:  # type: ignore[type-arg]
    """Split inline text into ("text", s), ("code", s), ("link", text, url) and ("mark", _Mark)."""
    parts: list[tuple] = []  # type: ignore[type-arg]
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n and text[i + 1] in _ESCAPABLE:
            parts.append(("text", text[i + 1]))
            i += 2
        elif c == "`":
            run = 1
            while i + run < n and text[i + run] == "`":
                run += 1
            close = re.compile(r"(?<!`)" + "`" * run + r"(?!`)").search(text, i + run)
            if close:
                code = text[i + run:close.start()].replace("\n", " ")
                if len(code) > 1 and code.startswith(" ") and code.endswith(" "):
                    code = code[1:-1]
                parts.append(("code", code))
                i = close.end()
            elif streaming:  # an open code span: everything so far is already code
                parts.append(("code", text[i + run:].replace("\n", " ")))
                i = n
            else:
                parts.append(("text", "`" * run))
                i += run
        elif c == "[":
            link = _LINK.match(text, i)
            if link:
                parts.append(("link", link.group(1), link.group(2)))
                i = link.end()
                continue
            partial = (_LINK_PARTIAL.match(text, i) or _BRACKET_PARTIAL.match(text, i)) if streaming else None
            if partial:  # "[text](http://exa" so far: show the text, not the symbols
                parts.append(("text", partial.group(1)))
                i = n
            else:
                parts.append(("text", "["))
                i += 1
        elif c in "*_~":
            mark = next((m for m in ("**", "__", "~~") if text.startswith(m, i)), c)
            if mark == "~":
                parts.append(("text", "~"))
                i += 1
                continue
            before = text[i - 1] if i else ""
            after = text[i + len(mark)] if i + len(mark) < n else ""
            if mark[0] == "_":  # snake_case_names must stay literal
                can_open = bool(after) and not after.isspace() and not before.isalnum()
                can_close = bool(before) and not before.isspace() and not after.isalnum()
            else:
                can_open = bool(after) and not after.isspace()
                can_close = bool(before) and not before.isspace()
            parts.append(("mark", _Mark(mark, can_open, can_close)))
            i += len(mark)
        else:
            j = i + 1
            while j < n and text[j] not in "\\`[*_~":
                j += 1
            parts.append(("text", text[i:j]))
            i = j
    return parts


def _pair(parts: list[tuple], streaming: bool) -> None:  # type: ignore[type-arg]
    stack: list[_Mark] = []
    for part in parts:
        if part[0] != "mark":
            continue
        mark: _Mark = part[1]
        if mark.can_close:
            found = next((k for k in range(len(stack) - 1, -1, -1) if stack[k].text == mark.text), None)
            if found is not None:
                del stack[found + 1:]  # anything opened inside stays literal
                stack.pop().role = "open"
                mark.role = "close"
                continue
        if mark.can_open:
            stack.append(mark)
    for leftover in stack:
        leftover.role = "pending" if streaming else "literal"


def inline(text: str, base: Style | None = None, streaming: bool = False) -> Text:
    """Render one run of inline Markdown."""
    parts = _scan(text, streaming)
    _pair(parts, streaming)
    out = Text()
    active: list[str] = []
    base = base or Style()
    for part in parts:
        kind = part[0]
        if kind == "text":
            out.append(part[1], style=base + _flags(active))
        elif kind == "code":
            out.append(part[1], style=base + CODE_STYLE)
        elif kind == "link":
            out.append(part[1], style=base + _flags(active) + Style(color=LINK_STYLE.color, underline=True,
                                                                     link=part[2]))
        else:
            mark: _Mark = part[1]
            if mark.role in ("open", "pending"):
                active.append(mark.text)
            elif mark.role == "close":
                for k in range(len(active) - 1, -1, -1):
                    if active[k] == mark.text:
                        del active[k]
                        break
            elif not (streaming and part is parts[-1]):  # a lone marker at the very end may still grow
                out.append(mark.text, style=base + _flags(active))
    return out


def _table(rows: list[str], streaming: bool) -> Text:
    cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in rows]
    has_header = len(rows) > 1 and bool(_TABLE_SEPARATOR.match(rows[1]))
    body = [r for k, r in enumerate(cells) if not (has_header and k == 1)]
    rendered = [[inline(c, Style(bold=True) if has_header and k == 0 else None, streaming) for c in r]
                for k, r in enumerate(body)]
    width = max((len(r) for r in rendered), default=0)
    widths = [max((r[c].cell_len for r in rendered if c < len(r)), default=0) for c in range(width)]
    out = Text()
    for k, row in enumerate(rendered):
        if k:
            out.append("\n")
        for c in range(width):
            cell = row[c] if c < len(row) else Text("")
            out.append_text(cell)
            out.append(" " * (widths[c] - cell.cell_len))
            if c < width - 1:
                out.append(" │ ", style=MUTED)
        if has_header and k == 0:
            out.append("\n" + "─┼─".join("─" * w for w in widths), style=MUTED)
    return out


def render_markdown(text: str, *, streaming: bool = False) -> Text:
    """Render Markdown to styled text. Pass streaming=True while the text is still arriving."""
    lines = text.replace("\r\n", "\n").split("\n")
    if streaming and len(lines) > 1 and lines[-1] == "":
        lines.pop()  # a trailing newline does not end a paragraph: the next token may continue it
    out = Text()
    need_blank = False
    in_code: str | None = None
    list_indent = -1  # indentation of the list item a continuation line belongs to
    paragraph: list[str] = []

    def emit(piece: Text) -> None:
        nonlocal need_blank
        if out.plain:
            out.append("\n")
            if need_blank:
                out.append("\n")
        need_blank = False
        out.append_text(piece)

    def flush_paragraph(final_line: bool) -> None:
        if paragraph:
            emit(inline("\n".join(paragraph), None, streaming and final_line))
            paragraph.clear()

    index = 0
    while index < len(lines):
        line = lines[index]
        last = index == len(lines) - 1
        index += 1
        fence = _FENCE.match(line)
        if in_code is not None:
            if fence and fence.group(1)[0] == in_code[0] and len(fence.group(1)) >= len(in_code):
                in_code = None
            else:
                emit(Text(line.expandtabs(4), style=CODE_STYLE))
            continue
        if fence:
            flush_paragraph(False)
            in_code = fence.group(1)
            list_indent = -1
            continue
        if not line.strip():
            flush_paragraph(False)
            if out.plain:
                need_blank = True
            list_indent = -1
            continue
        if streaming and last and (_HEADING_EMPTY.match(line) or _RULE_PARTIAL.match(line)
                                   or _LIST_EMPTY.match(line)):
            flush_paragraph(False)
            continue  # a marker with nothing after it yet: wait for the next characters
        heading = _HEADING.match(line)
        if heading:
            flush_paragraph(False)
            level = len(heading.group(1))
            emit(inline(heading.group(2), HEADINGS.get(level, HEADING_DEFAULT), streaming and last))
            list_indent = -1
            continue
        if _RULE.match(line):
            flush_paragraph(False)
            emit(Text("─" * RULE_WIDTH, style=MUTED))
            list_indent = -1
            continue
        item = _LIST.match(line)
        if item:
            flush_paragraph(False)
            depth = min(len(item.group(1).expandtabs(4)) // 2, 4)
            marker = item.group(2)
            glyph = BULLETS[min(depth, 2)] if marker in "-*+" else marker
            piece = Text("  " * depth)
            piece.append(f"{glyph} ", style=MUTED if marker in "-*+" else Style(bold=True, color="#6e7681"))
            piece.append_text(inline(item.group(3), None, streaming and last))
            emit(piece)
            list_indent = depth * 2
            continue
        quote = _QUOTE.match(line)
        if quote:
            flush_paragraph(False)
            piece = Text("▎ ", style=MUTED)
            piece.append_text(inline(quote.group(1), QUOTE_STYLE, streaming and last))
            emit(piece)
            list_indent = -1
            continue
        if line.lstrip().startswith("|"):
            flush_paragraph(False)
            rows = [line]
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                rows.append(lines[index])
                index += 1
            emit(_table(rows, streaming and index >= len(lines)))
            list_indent = -1
            continue
        if list_indent >= 0 and line.startswith(" " * (list_indent + 2)):
            flush_paragraph(False)  # the wrapped second line of a list item
            piece = Text(" " * (list_indent + 2))
            piece.append_text(inline(line.strip(), None, streaming and last))
            emit(piece)
            continue
        list_indent = -1
        paragraph.append(line)
    flush_paragraph(True)
    return out
