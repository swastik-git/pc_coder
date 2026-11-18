"""Language server client and tools, tested against a small real-protocol server over stdio."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pcoder.lsp import (
    LspError,
    LspManager,
    apply_text_edits,
    column_to_utf16,
    load_specs,
    path_to_uri,
    uri_to_path,
    utf16_to_column,
)
from pcoder.tools.lsptools import LspTools
from pcoder.tools.workspace import Workspace, WorkspaceError

SERVER = str(Path(__file__).parent / "fake_lsp_server.py")

SOURCE = """def alpha(x):
    return beta(x)

def beta(y):
    return y + 1

print(alpha(2))
"""


@pytest.fixture
def project(tmp_path: Path):
    (tmp_path / "mod.py").write_text(SOURCE, encoding="utf-8")
    (tmp_path / "other.py").write_text("from mod import alpha\nalpha(1)\n", encoding="utf-8")
    return tmp_path


def make_tools(root: Path, *flags: str, tmp: Path | None = None):
    config = (tmp or root.parent) / f"lsp-{'-'.join(flags) or 'push'}.json"
    config.write_text(json.dumps({"python": {"command": [sys.executable, SERVER, *flags]}}),
                      encoding="utf-8")
    manager = LspManager(root, config)
    return LspTools(Workspace(root), manager), manager


@pytest.fixture(params=[(), ("--pull",)], ids=["push-diagnostics", "pull-diagnostics"])
def tools(request, project):
    t, manager = make_tools(project, *request.param)
    yield t
    manager.close()


def test_hover_definition_references(tools):
    out = tools.query({"action": "hover", "path": "mod.py", "line": 2, "symbol": "beta"})
    assert "beta" in out
    out = tools.query({"action": "definition", "path": "mod.py", "line": 2, "symbol": "beta"})
    assert out.startswith("mod.py:4:")
    refs = tools.query({"action": "references", "path": "mod.py", "line": 4, "symbol": "beta"})
    assert refs.count("mod.py:") == 2


def test_document_symbols_and_empty_workspace_symbols(tools):
    out = tools.query({"action": "symbols", "path": "mod.py"})
    assert "alpha" in out and "beta" in out
    assert "no symbols" in tools.query({"action": "symbols", "query": "zzz"})


def test_diagnostics_follow_edits(tools, project):
    clean = tools.query({"action": "diagnostics", "path": "mod.py"})
    assert "no problems" in clean
    (project / "mod.py").write_text(SOURCE + "BAD = 1\n", encoding="utf-8")
    out = tools.query({"action": "diagnostics", "path": "mod.py"})
    assert "mod.py:8:1 error [E1] fake: BAD thing" in out


def test_rename_across_the_file_and_preview(tools, project):
    preview = tools.rename({"path": "mod.py", "line": 4, "symbol": "beta", "new_name": "gamma",
                            "preview": True})
    assert "would change" in preview and "mod.py (2)" in preview
    assert "beta" in (project / "mod.py").read_text(encoding="utf-8")
    done = tools.rename({"path": "mod.py", "line": 4, "symbol": "beta", "new_name": "gamma"})
    assert "2 edits" in done
    text = (project / "mod.py").read_text(encoding="utf-8")
    assert "beta" not in text and text.count("gamma") == 2
    assert "mod.py" in tools.ws.session_touched


def test_rename_keeps_crlf_and_rejects_bad_names(tools, project):
    (project / "mod.py").write_bytes(SOURCE.replace("\n", "\r\n").encode())
    tools.rename({"path": "mod.py", "line": 4, "symbol": "beta", "new_name": "gamma"})
    raw = (project / "mod.py").read_bytes()
    assert raw.count(b"\r\n") == SOURCE.count("\n") and b"\n" not in raw.replace(b"\r\n", b"")
    with pytest.raises(WorkspaceError):
        tools.rename({"path": "mod.py", "line": 1, "symbol": "alpha", "new_name": "a b"})


def test_position_errors_are_clear(tools):
    with pytest.raises(WorkspaceError, match="does not appear on line 1"):
        tools.query({"action": "hover", "path": "mod.py", "line": 1, "symbol": "nothere"})
    with pytest.raises(WorkspaceError, match="line must be between"):
        tools.query({"action": "hover", "path": "mod.py", "line": 99})
    with pytest.raises(WorkspaceError, match="action must be"):
        tools.query({"action": "explode", "path": "mod.py"})


def test_paths_are_contained_and_secret_files_refused(tools, project):
    with pytest.raises(WorkspaceError):
        tools.query({"action": "hover", "path": "../outside.py", "line": 1})
    (project / ".env").write_text("X=1", encoding="utf-8")
    with pytest.raises(WorkspaceError):
        tools.query({"action": "hover", "path": ".env", "line": 1})


def test_missing_server_gives_install_advice(project, tmp_path, monkeypatch):
    monkeypatch.setattr("pcoder.lsp.which", lambda c: None)
    manager = LspManager(project, tmp_path / "none.json")
    t = LspTools(Workspace(project), manager)
    out = t.query({"action": "hover", "path": "mod.py", "line": 1})
    assert "not installed" in out and "pip install pyright" in out
    (project / "x.rb").write_text("puts 1", encoding="utf-8")
    assert "no language server is configured" in t.query({"action": "hover", "path": "x.rb", "line": 1})


def test_crashed_server_restarts(tools):
    assert "alpha" in tools.query({"action": "symbols", "path": "mod.py"})
    client = tools.manager.client_for(tools.ws.root / "mod.py")
    client._proc.kill()
    client._proc.wait()
    client.alive = False
    assert "alpha" in tools.query({"action": "symbols", "path": "mod.py"})


def test_rename_edits_outside_project_are_refused(tools, project, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "ext.py"
    outside.write_text("alpha = 1\n", encoding="utf-8")
    edit = {"changes": {path_to_uri(outside): [
        {"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 5}},
         "newText": "z"}]}}
    plan = tools._collect(edit)
    with pytest.raises(WorkspaceError, match="outside the workspace"):
        tools.ws.resolve(str(next(iter(plan))))
    assert outside.read_text(encoding="utf-8") == "alpha = 1\n"


def test_file_operations_in_a_rename_are_refused(tools):
    with pytest.raises(WorkspaceError, match="file operations"):
        tools._collect({"documentChanges": [{"kind": "rename", "oldUri": "a", "newUri": "b"}]})


# ----- pure helpers ------------------------------------------------------------------------


def test_utf16_columns_round_trip_with_emoji():
    line = "x = '😀' + name"
    col = line.index("name")
    units = column_to_utf16(line, col)
    assert units == col + 1  # the emoji takes two UTF-16 units but one character
    assert utf16_to_column(line, units) == col


def test_apply_text_edits_handles_multiple_edits_and_endings():
    text = "one two\r\nthree two\n"
    edits = [{"range": {"start": {"line": 0, "character": 4}, "end": {"line": 0, "character": 7}},
              "newText": "2"},
             {"range": {"start": {"line": 1, "character": 6}, "end": {"line": 1, "character": 9}},
              "newText": "2"}]
    assert apply_text_edits(text, edits) == "one 2\r\nthree 2\n"


def test_overlapping_edits_are_refused():
    text = "abcdef\n"
    a = {"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 4}}, "newText": "x"}
    b = {"range": {"start": {"line": 0, "character": 2}, "end": {"line": 0, "character": 5}}, "newText": "y"}
    with pytest.raises(LspError, match="overlapping"):
        apply_text_edits(text, [a, b])


def test_uri_round_trip_with_spaces(tmp_path):
    p = tmp_path / "my dir" / "f.py"
    p.parent.mkdir()
    p.write_text("x", encoding="utf-8")
    assert uri_to_path(path_to_uri(p)).resolve() == p.resolve()


def test_config_can_add_and_override_servers(tmp_path):
    cfg = tmp_path / "lsp.json"
    cfg.write_text(json.dumps({"zig": {"command": ["zls"], "extensions": [".zig"]},
                               "go": {"command": ["my-gopls"]}, "bad": "nope",
                               "empty": {"command": []}}), encoding="utf-8")
    specs = {s.key: s for s in load_specs(cfg)}
    assert specs["zig"].extensions == (".zig",)
    assert specs["go"].command == ("my-gopls",) and specs["go"].extensions == (".go",)
    assert "bad" not in specs and "empty" not in specs


def test_broken_config_file_is_ignored(tmp_path):
    cfg = tmp_path / "lsp.json"
    cfg.write_text("{not json", encoding="utf-8")
    assert {s.key for s in load_specs(cfg)} >= {"python", "go", "typescript"}


def test_position_without_a_symbol_skips_declaration_keywords(tools):
    # "def alpha(x):" -> the name alpha, not the keyword def (the fake server resolves by word)
    out = tools.query({"action": "hover", "path": "mod.py", "line": 1})
    assert "alpha" in out
    done = tools.rename({"path": "mod.py", "line": 4, "new_name": "gamma"})
    assert "2 edits" in done


def test_workspace_symbols_need_a_query(tools):
    with pytest.raises(WorkspaceError, match="give a path"):
        tools.query({"action": "symbols"})
