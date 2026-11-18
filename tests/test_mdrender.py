"""The streaming-safe Markdown renderer: complete text, half-written text, and speed."""

from __future__ import annotations

import re
import time

import pytest

from pcoder.mdrender import render_markdown

SAMPLE = """# Title here

Some **bold words**, *italic bits*, `inline code` and a [link text](http://example.com/a) in a line.
A second line with ~~struck~~ text and snake_case_name kept as is.

## Steps

1. First step with **emphasis**
2. Second step
   - nested bullet
   - another bullet
- plain bullet

> a quoted line with `code`

---

| name | value |
|------|-------|
| alpha | **one** |
| beta | two |

Final paragraph with a **long bold phrase that closes** and trailing words.
"""


def styled(text, **kw):
    """(plain text, set of (substring, style flags)) helper for assertions."""
    out = render_markdown(text, **kw)
    return out.plain, out


def spans_of(out, needle, attr):
    start = out.plain.index(needle)
    for span in out.spans:
        style = span.style
        if hasattr(style, attr) and getattr(style, attr) and span.start <= start < span.end:
            return True
    return False


def test_complete_markdown_renders_without_any_raw_symbols():
    plain, out = styled(SAMPLE)
    for raw in ("**", "~~", "`", "](", "# Title", "## Steps", "|---"):
        assert raw not in plain, raw
    assert "Title here" in plain and "Steps" in plain
    assert "snake_case_name" in plain  # underscores inside words stay
    assert spans_of(out, "bold words", "bold")
    assert spans_of(out, "italic bits", "italic")
    assert spans_of(out, "struck", "strike")
    assert spans_of(out, "link text", "underline")
    assert "•" in plain and "1. First step" in plain and "◦ nested bullet" in plain
    assert "▎ a quoted line with code" in plain
    assert "─" * 10 in plain


def test_table_is_aligned_with_a_header_rule():
    plain = render_markdown("| name | value |\n|---|---|\n| alpha | 1 |\n| b | 22 |").plain
    lines = plain.split("\n")
    assert lines[0].startswith("name ") and "│" in lines[0]
    assert set(lines[1]) <= set("─┼")
    assert lines[2].split("│")[0].strip() == "alpha" and lines[3].split("│")[0].strip() == "b"
    assert len({len(line) for line in (lines[0], lines[2], lines[3])}) == 1  # columns line up


def test_unclosed_markers_are_styled_while_streaming_and_literal_when_final():
    plain, out = styled("this is **bold so far", streaming=True)
    assert plain == "this is bold so far" and spans_of(out, "bold so far", "bold")
    plain, out = styled("use `open code", streaming=True)
    assert plain == "use open code"
    plain, _ = styled("this is **bold so far")  # the text is finished: the asterisks were real
    assert plain == "this is **bold so far"


def test_partial_links_and_headings_show_text_not_symbols_while_streaming():
    assert render_markdown("see [the docs](http://exa", streaming=True).plain == "see the docs"
    assert render_markdown("see [the do", streaming=True).plain == "see the do"
    assert render_markdown("Intro\n\n##", streaming=True).plain == "Intro"
    assert render_markdown("Intro\n\n## Head", streaming=True).plain == "Intro\n\nHead"
    assert render_markdown("Intro\n\n-", streaming=True).plain == "Intro"
    assert render_markdown("1.", streaming=True).plain == ""
    assert render_markdown("word *", streaming=True).plain == "word "


def test_a_trailing_newline_does_not_close_an_open_marker_while_streaming():
    plain, out = styled("a **bold\n", streaming=True)
    assert plain == "a bold" and spans_of(out, "bold", "bold")


def test_literal_asterisks_and_escapes_are_left_alone():
    assert render_markdown("2 * 3 * 4 = 24").plain == "2 * 3 * 4 = 24"
    assert render_markdown("pass *args and **kwargs").plain == "pass *args and **kwargs"
    assert render_markdown(r"\*not italic\* and \`not code\`").plain == "*not italic* and `not code`"
    assert render_markdown("my_var_name and `__init__.py`").plain == "my_var_name and __init__.py"


def test_nesting_and_mixed_markers():
    plain, out = styled("**bold and *italic inside* done**")
    assert plain == "bold and italic inside done"
    assert spans_of(out, "italic inside", "italic") and spans_of(out, "italic inside", "bold")
    assert spans_of(out, "done", "bold") and not spans_of(out, "done", "italic")


def test_every_prefix_of_a_well_formed_document_shows_no_raw_markers():
    forbidden = re.compile(r"\*\*|~~|`|\]\(|^#{1,6}( |$)|\[[^\]]*$", re.MULTILINE)
    for end in range(len(SAMPLE) + 1):
        plain = render_markdown(SAMPLE[:end], streaming=True).plain
        assert not forbidden.search(plain), (end, SAMPLE[max(0, end - 30):end], plain[-60:])


def test_code_fences_inside_text_are_shown_without_the_fence_marks():
    plain = render_markdown("before\n```py\nx = 1\n```\nafter").plain
    assert plain == "before\nx = 1\nafter"
    assert "```" not in render_markdown("a\n```\nunclosed code", streaming=True).plain


def test_lists_keep_depth_and_wrapped_lines_indent():
    plain = render_markdown("- top\n  - child\n    - grandchild\n  continued text\n- next").plain.split("\n")
    assert plain[0] == "• top" and plain[1] == "  ◦ child" and plain[2].startswith("    ▪ grandchild")
    assert plain[-1] == "• next"


def test_blank_lines_collapse_and_empty_input_is_fine():
    assert render_markdown("").plain == ""
    assert render_markdown("a\n\n\n\nb").plain == "a\n\nb"
    assert render_markdown("   \n").plain == ""


def test_weird_input_never_raises():
    nasty = ["*" * 50, "`" * 7, "[" * 20 + "]" * 20, "**_*~~`[" * 10, "|" * 30, "> " * 30, "\\", "\x00\x1b[31m",
             "- " * 100, "# " + "x" * 5000, "a\r\nb\r\n", "😀 **émoji** `ünïcode`"]
    for text in nasty:
        for streaming in (True, False):
            render_markdown(text, streaming=streaming)


def test_large_documents_render_quickly():
    doc = SAMPLE * 40
    assert len(doc) > 15000
    start = time.perf_counter()
    for _ in range(5):
        render_markdown(doc, streaming=True)
    assert (time.perf_counter() - start) / 5 < 0.5


@pytest.mark.parametrize("heading,flag", [("# One", "underline"), ("## Two", "bold"), ("#### Four", "bold")])
def test_headings_are_styled(heading, flag):
    out = render_markdown(heading)
    assert not heading.startswith(out.plain[:1]) or out.plain in ("One", "Two", "Four")
    assert spans_of(out, out.plain, flag)
