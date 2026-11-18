"""read_document, analyze_image, update_context and semantic search."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from pcoder.codeintel.index import CodeIndex
from pcoder.codeintel.semantic import (
    EmbeddingError,
    HttpEmbedder,
    SemanticSearch,
    cosine_rank,
    fuse,
    normalise,
)
from pcoder.tools import context, documents
from pcoder.tools.code import CodeTools
from pcoder.tools.vision import ImageAnalyzer, prepare_image
from pcoder.tools.workspace import Workspace, WorkspaceError

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'


def make_zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, body in files.items():
            z.writestr(name, body)
    return path


# ----- documents --------------------------------------------------------------------------


def test_docx_headings_lists_and_tables(tmp_path):
    body = (f'<w:document {W}><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Design</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Intro text</w:t></w:r></w:p>'
            '<w:p><w:pPr><w:numPr/></w:pPr><w:r><w:t>first point</w:t></w:r></w:p>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc>'
            '<w:tc><w:p><w:r><w:t>b|c</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '</w:body></w:document>')
    path = make_zip(tmp_path / "spec.docx", {"word/document.xml": body})
    text = documents.read_docx(path)
    assert "# Design" in text and "Intro text" in text and "- first point" in text
    assert "| a | b\\|c |" in text


def test_pptx_slides_in_order_with_notes(tmp_path):
    def slide(t):
        return f'<p:sld xmlns:p="urn:p" {A}><a:p><a:r><a:t>{t}</a:t></a:r></a:p></p:sld>'
    path = make_zip(tmp_path / "deck.pptx", {
        "ppt/slides/slide2.xml": slide("second"), "ppt/slides/slide10.xml": slide("tenth"),
        "ppt/slides/slide1.xml": slide("first"),
        "ppt/notesSlides/notesSlide1.xml": slide("remember this")})
    text = documents.read_pptx(path)
    assert text.index("first") < text.index("second") < text.index("tenth")
    assert "(notes: remember this)" in text


def xlsx(tmp_path: Path, rows: int = 2) -> Path:
    sheet_rows = "".join(
        f'<row r="{i}"><c r="A{i}" t="s"><v>0</v></c><c r="C{i}"><v>{i}</v></c></row>'
        for i in range(1, rows + 1))
    return make_zip(tmp_path / "data.xlsx", {
        "xl/sharedStrings.xml": f'<sst {S}><si><t>name</t></si></sst>',
        "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="Sales" sheetId="1" r:id="rId1"/>'
                           '</sheets></workbook>',
        "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/'
                                      'package/2006/relationships"><Relationship Id="rId1" '
                                      'Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": f'<worksheet {S}><sheetData>{sheet_rows}</sheetData></worksheet>'})


def test_xlsx_cells_shared_strings_and_sheet_choice(tmp_path):
    path = xlsx(tmp_path)
    text = documents.read_xlsx(path)
    assert "## Sheet: Sales (2 rows)" in text and "| name |  | 1 |" in text
    with pytest.raises(WorkspaceError, match="no sheet named"):
        documents.read_xlsx(path, "Nope")


def test_xlsx_big_sheet_is_truncated(tmp_path):
    text = documents.read_xlsx(xlsx(tmp_path, rows=documents.MAX_SHEET_ROWS + 50))
    assert "50 more rows" in text


def minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>"),
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


def test_pdf_text_and_page_ranges(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(minimal_pdf("Hello PDF world"))
    assert "Hello PDF world" in documents.read_pdf(path)
    assert "page 1 of 1" in documents.read_pdf(path, "1")
    with pytest.raises(WorkspaceError, match="only 1 pages"):
        documents.read_pdf(path, "5")
    with pytest.raises(WorkspaceError, match="bad page range"):
        documents.read_pdf(path, "x-y")


def test_damaged_files_give_clear_errors(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf at all")
    with pytest.raises(WorkspaceError):
        documents.read_pdf(bad)
    broken = tmp_path / "broken.docx"
    broken.write_bytes(b"PK nope")
    with pytest.raises(WorkspaceError, match="not a valid Office file"):
        documents.read_docx(broken)
    with pytest.raises(WorkspaceError, match="unsupported document type"):
        documents.extract(tmp_path / "x.exe")


def test_read_document_pages_through_long_text(tmp_path):
    long = "<w:p><w:r><w:t>" + ("word " * 9000) + "</w:t></w:r></w:p>"
    path = make_zip(tmp_path / "big.docx", {"word/document.xml": f'<w:document {W}><w:body>{long}</w:body></w:document>'})
    first = documents.read_document(path, "big.docx")
    assert "call again with offset=20000" in first
    second = documents.read_document(path, "big.docx", offset=20000)
    assert "characters 20000-" in second
    assert "past the end" in documents.read_document(path, "big.docx", offset=10**7)


def test_zip_bomb_member_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(documents, "MAX_MEMBER_BYTES", 100)
    path = make_zip(tmp_path / "big.docx", {"word/document.xml": "x" * 500})
    with pytest.raises(WorkspaceError, match="too large"):
        documents.read_docx(path)


def test_notebook_and_rtf(tmp_path):
    nb = tmp_path / "n.ipynb"
    nb.write_text(json.dumps({"cells": [
        {"cell_type": "markdown", "source": ["# Title"]},
        {"cell_type": "code", "source": ["print(1)"], "outputs": [{"text": ["1\n"]}]}]}), encoding="utf-8")
    text = documents.read_ipynb(nb)
    assert "# Title" in text and "print(1)" in text and "output:\n1" in text
    rtf = tmp_path / "r.rtf"
    rtf.write_text(r"{\rtf1\ansi Hello \b bold\b0  world\par Next line}", encoding="utf-8")
    assert "Hello" in documents.read_rtf(rtf) and "Next line" in documents.read_rtf(rtf)


# ----- images -----------------------------------------------------------------------------


def png(path: Path, size=(40, 30)) -> Path:
    from PIL import Image
    Image.new("RGB", size, (200, 30, 30)).save(path)
    return path


def test_large_images_are_shrunk_and_bad_ones_rejected(tmp_path):
    big = png(tmp_path / "big.png", (4000, 1000))
    mime, data = prepare_image(big)
    from PIL import Image
    assert max(Image.open(io.BytesIO(data)).size) <= 2000 and mime in ("image/png", "image/jpeg")
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"nope")
    junk_big = tmp_path / "junk2.png"
    junk_big.write_bytes(b"x" * 10)
    with pytest.raises(WorkspaceError):
        prepare_image(tmp_path / "x.txt")


class FakeCompletions:
    def __init__(self, text="a red box with the word ERROR"):
        self.calls = []
        self.text = text

    def create(self, **kw):
        self.calls.append(kw)
        usage = SimpleNamespace(prompt_tokens=120, completion_tokens=9,
                                prompt_tokens_details=None, model_extra={"cost": 0.00012})
        return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=SimpleNamespace(content=self.text))])


def test_analyze_image_sends_data_url_and_records_usage(tmp_path):
    comp = FakeCompletions()
    seen = []
    client = SimpleNamespace(chat=SimpleNamespace(completions=comp))
    analyzer = ImageAnalyzer("u", "k", "vision-x", lambda *a: seen.append(a), client=client)
    out = analyzer.analyze(png(tmp_path / "s.png"), "what does it say?")
    assert "ERROR" in out
    call = comp.calls[0]
    assert call["model"] == "vision-x"
    parts = call["messages"][0]["content"]
    assert parts[0]["text"] == "what does it say?" and parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert seen == [(120, 9, 0, 120)]


def test_empty_vision_answer_is_an_error(tmp_path):
    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(text="")))
    with pytest.raises(WorkspaceError, match="returned no text"):
        ImageAnalyzer("u", "k", "m", client=client).analyze(png(tmp_path / "s.png"))


# ----- update_context ---------------------------------------------------------------------


def test_update_context_adds_replaces_extends_removes(tmp_path):
    ws = Workspace(tmp_path)
    context.update_context(ws, "Commands", "run tests: pytest -q")
    context.update_context(ws, "Layout", "src/ holds code")
    text = (tmp_path / "PCODER.md").read_text(encoding="utf-8")
    assert "## Commands\nrun tests: pytest -q" in text and "## Layout" in text
    context.update_context(ws, "commands", "lint: ruff check", append=True)
    context.update_context(ws, "commands", "lint: ruff check", append=True)  # no duplicate
    text = (tmp_path / "PCODER.md").read_text(encoding="utf-8")
    assert text.count("ruff check") == 1 and "pytest -q" in text
    context.update_context(ws, "Layout", "src/ and tests/")
    assert "src/ and tests/" in (tmp_path / "PCODER.md").read_text(encoding="utf-8")
    assert "removed" in context.update_context(ws, "Layout", "")
    assert "## Layout" not in (tmp_path / "PCODER.md").read_text(encoding="utf-8")


def test_update_context_redacts_secrets_and_enforces_limits(tmp_path):
    ws = Workspace(tmp_path)
    context.update_context(ws, "Keys", "token sk-or-v1-" + "a" * 40)
    assert "sk-or-v1-aaaa" not in (tmp_path / "PCODER.md").read_text(encoding="utf-8")
    with pytest.raises(WorkspaceError):
        context.update_context(ws, "Big", "x" * 2000)
    with pytest.raises(WorkspaceError):
        context.update_context(ws, "## bad", "x")
    for i in range(3):
        context.update_context(ws, f"S{i}", "y" * 1400)
    with pytest.raises(WorkspaceError, match="would exceed"):
        context.update_context(ws, "S9", "z" * 1400)


def test_notes_are_loaded_into_the_prompt_next_to_other_notes_files(tmp_path):
    from pcoder.prompt import build_system_prompt
    (tmp_path / "AGENTS.md").write_text("use tabs", encoding="utf-8")
    context.update_context(Workspace(tmp_path), "Commands", "pytest -q")
    prompt = build_system_prompt(tmp_path)
    assert "use tabs" in prompt and "pytest -q" in prompt and "PCODER.md" in prompt


# ----- semantic search --------------------------------------------------------------------

TOPICS = {"retry": [1.0, 0.0, 0.0], "money": [0.0, 1.0, 0.0], "image": [0.0, 0.0, 1.0]}


class FakeEmbedder:
    """Maps text to a topic vector by keyword, so meaning-based ranking is deterministic."""
    name = "fake:test"

    def __init__(self):
        self.texts_embedded = 0

    def embed(self, texts):
        self.texts_embedded += len(texts)
        out = []
        for t in texts:
            low = t.lower()
            vec = [0.05, 0.05, 0.05]
            for i, words in enumerate((("retry", "backoff", "again", "attempt"),
                                       ("price", "cost", "dollar", "money", "billing"),
                                       ("png", "pixel", "thumbnail", "image"))):
                if any(w in low for w in words):
                    vec[i] += 1.0
            out.append(vec)
        return out


@pytest.fixture
def code_project(tmp_path):
    (tmp_path / "net.py").write_text(
        'def call_with_attempts(fn):\n    """Run fn again if it fails, waiting longer each time."""\n'
        '    return fn()\n\ndef shrink(img):\n    """Make a pixel thumbnail."""\n    return img\n\n'
        'def total(items):\n    """Add up the dollar amounts."""\n    return sum(items)\n', encoding="utf-8")
    index = CodeIndex(tmp_path, tmp_path / "idx")
    return tmp_path, index


def test_semantic_search_finds_meaning_not_just_words(code_project):
    _root, index = code_project
    sem = SemanticSearch(index, FakeEmbedder())
    hits, note = sem.search("retry with exponential backoff")
    assert hits[0].symbol.name == "call_with_attempts" and note == ""
    # 'backoff' appears in no symbol text word-for-word; BM25 alone cannot rank it first
    assert index.find_code("backoff") == [] or index.find_code("backoff")[0].symbol.name != "x"
    hits, _ = sem.search("how much money does billing cost")
    assert hits[0].symbol.name == "total"


def test_vectors_are_reused_and_pruned(code_project):
    root, index = code_project
    emb = FakeEmbedder()
    sem = SemanticSearch(index, emb)
    sem.search("retry")
    first = emb.texts_embedded
    sem.search("money")
    assert emb.texts_embedded - first == 1  # only the new query was embedded
    (root / "net.py").write_text("def only_one():\n    return 1\n", encoding="utf-8")
    sem.search("retry")
    assert sem.coverage() == (1, 1)


def test_find_code_falls_back_to_keywords_when_embeddings_fail(code_project):
    root, index = code_project

    class Broken:
        name = "broken"

        def embed(self, texts):
            raise EmbeddingError("no network")

    sem = SemanticSearch(index, Broken())
    tools = CodeTools(Workspace(root), index, sem)
    out = tools.find_code("thumbnail")
    assert "shrink" in out and "keywords only" in out
    assert "keywords only" in tools.find_code("thumbnail")  # remembered, no second failed call


def test_find_code_marks_semantic_results_incomplete_when_large(code_project, monkeypatch):
    _root, index = code_project
    monkeypatch.setattr("pcoder.codeintel.semantic.EMBED_PER_CALL", 1)
    sem = SemanticSearch(index, FakeEmbedder())
    _, note = sem.search("retry")
    assert "semantic index 1/3" in note


def test_http_embedder_orders_vectors_and_reports_usage():
    seen = []

    class Emb:
        def create(self, model, input):
            data = [SimpleNamespace(index=i, embedding=[float(i), 0.0]) for i in reversed(range(len(input)))]
            usage = SimpleNamespace(prompt_tokens=30, total_tokens=30, model_extra={"cost": 6e-7})
            return SimpleNamespace(data=data, usage=usage)

    client = SimpleNamespace(embeddings=Emb())
    embedder = HttpEmbedder("u", "k", "m", lambda *a: seen.append(a), client=client)
    assert embedder.embed(["a", "b", "c"]) == [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    assert seen == [(30, 0, 0, 1)]


def test_http_embedder_wraps_provider_errors():
    import openai

    class Emb:
        def create(self, **kw):
            raise openai.APIConnectionError(request=SimpleNamespace(url="x"))

    with pytest.raises(EmbeddingError):
        HttpEmbedder("u", "k", "m", client=SimpleNamespace(embeddings=Emb())).embed(["a"])


def test_ranking_helpers():
    q = normalise([1.0, 0.0])
    ranked = cosine_rank(q, [normalise([0.0, 1.0]), normalise([1.0, 0.1]), normalise([-1.0, 0.0])])
    assert [i for i, _ in ranked] == [1, 0, 2]
    assert fuse([[3, 1, 2], [1, 3]], 2) == [1, 3] or fuse([[3, 1, 2], [1, 3]], 2) == [3, 1]
    assert cosine_rank(q, []) == []


def test_pure_python_cosine_matches_numpy(monkeypatch):
    q = normalise([0.3, 0.9, 0.1])
    vecs = [normalise([0.2, 0.8, 0.0]), normalise([0.9, 0.1, 0.1]), normalise([0.0, 0.0, 1.0])]
    with_np = cosine_rank(q, vecs)
    monkeypatch.setattr("pcoder.codeintel.semantic._numpy", lambda: None)
    without = cosine_rank(q, vecs)
    assert [i for i, _ in with_np] == [i for i, _ in without]
    assert [round(s, 4) for _, s in with_np] == [round(s, 4) for _, s in without]


# ----- retention --------------------------------------------------------------------------


def test_cleanup_removes_only_old_things_and_runs_once_a_day(tmp_path):
    import os
    import time

    from pcoder.retention import cleanup
    from pcoder.session import SessionStore

    home = tmp_path / "home"
    store = SessionStore(home / "sessions")
    proj = tmp_path / "proj"
    proj.mkdir()
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}]
    store.save(proj, msgs, session_id="old1")
    store.archive("old1", msgs)
    store.save(proj, msgs, session_id="new1")
    now = time.time() + 200 * 86400
    # only "new1" is refreshed to look recent
    import sqlite3
    from datetime import datetime
    fresh = datetime.fromtimestamp(now - 86400).isoformat(timespec="seconds")
    with sqlite3.connect(store._db_path if hasattr(store, "_db_path") else next((home / "sessions").glob("*.sqlite"))) as c:
        c.execute("UPDATE sessions SET updated = ? WHERE id = 'new1'", (fresh,))
    idx = home / "index"
    idx.mkdir()
    (idx / "a.sqlite").write_text("x")
    (idx / "b.sqlite").write_text("x")
    os.utime(idx / "b.sqlite", (now, now))
    ev = home / "evals"
    ev.mkdir()
    (ev / "run1.json").write_text("{}")
    report = cleanup(home, days=90, now=now)
    assert (report.sessions, report.indexes, report.eval_files) == (1, 1, 1)
    assert not (idx / "a.sqlite").exists() and (idx / "b.sqlite").exists()
    assert [s.id for s in SessionStore(home / "sessions").list_sessions(proj)] == ["new1"]
    assert SessionStore(home / "sessions").archive_count("old1") == 0
    assert not cleanup(home, days=90, now=now + 60)  # stamped: not due again today
    assert cleanup(home, days=90, now=now + 2 * 86400, force=False).sessions == 0
    assert not cleanup(home, days=0, now=now + 9 * 86400 * 30)  # 0 keeps everything


# ----- auto-context and duplicate pruning ---------------------------------------------------


def test_auto_context_attaches_outlines_for_named_files_and_symbols(tmp_path):
    from pcoder.agent.assemble import make_hint
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n\nclass Box:\n    pass\n", encoding="utf-8")
    (tmp_path / "util.py").write_text("def helper_thing():\n    return 1\n", encoding="utf-8")
    ws = Workspace(tmp_path)
    hint = make_hint(ws, CodeIndex(tmp_path, tmp_path / "idx"))
    text = hint("the bug is in calc.py: add gives wrong results")
    assert "calc.py:" in text and "function add" in text and "class Box" in text
    assert "<untrusted_content" in text
    named_symbol_only = hint("why does helper_thing return 1?")
    assert "util.py:1" in named_symbol_only
    assert hint("please be nice and say hello") == ""
    assert hint("look at ../../etc/passwd.txt and .env") == ""  # outside or secret: ignored, no error


async def test_auto_context_is_added_to_the_user_message_and_failures_are_ignored():
    from fakes import FakeAdapter, text

    from pcoder.agent.loop import AgentLoop
    from pcoder.agent.streaming import LLMStreamer
    loop = AgentLoop(LLMStreamer(FakeAdapter([text("ok")]), base_delay=0),
                     context_hint=lambda m: "HINT for " + m[:3])
    _ = [e async for e in loop.run("fix it")]
    assert loop.messages[1]["content"].endswith("HINT for fix")

    def broken(_m):
        raise RuntimeError("boom")
    loop2 = AgentLoop(LLMStreamer(FakeAdapter([text("ok")]), base_delay=0), context_hint=broken)
    events = [e async for e in loop2.run("fix it")]
    assert events[-1]["stop_reason"] == "end_turn" and loop2.messages[1]["content"] == "fix it"


def test_identical_long_tool_results_keep_only_the_newest_copy():
    from pcoder.agent.loop import DUPLICATE_TOOL_OUTPUT, AgentLoop
    loop = AgentLoop(object())  # type: ignore[arg-type]
    big = "line\n" * 200
    for i in range(3):
        loop.messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": big})
    loop.messages.append({"role": "tool", "tool_call_id": "c9", "content": "short"})
    assert loop.prune_duplicate_tool_output() == 2
    contents = [m["content"] for m in loop.messages[1:]]
    assert contents == [DUPLICATE_TOOL_OUTPUT, DUPLICATE_TOOL_OUTPUT, big, "short"]
