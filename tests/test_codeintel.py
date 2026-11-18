import threading
from pathlib import Path

import pytest

from pcoder.codeintel.index import CodeIndex, resolve_import
from pcoder.codeintel.parsers import extract_imports, extract_symbols, language_for
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.workspace import Workspace

PY = '''"""Models."""
import os
from .util import helper
from app import util

class User:
    """A user account."""
    def __init__(self, name):
        self.name = name

    async def save(self):
        return os.getcwd()

def make_user(name):
    """Create a user."""
    return User(name)

def outer():
    def inner():
        pass
'''

JS = """import fs from 'fs';
import { helper as h } from './util';
const x = require('./other');
export class Repo extends Base {
  constructor(a) { super(a); }
  async find(id) { return 1; }
  static create() {}
  get name() { return 1; }
}
export function helper(a, b) { return a + b; }
const arrow = (a) => a * 2;
export const handler = async function (req) {};
function* gen() {}
"""

TS = """interface User { id: number }
type Id = string | number;
enum Color { Red, Green }
abstract class Shape { abstract area(): number; }
export class Svc implements User {
  private count = 0;
  run(a: number): void {}
  handler = (x: number) => x;
}
export const fn = (a: number): number => a;
namespace NS { export function inner() {} }
"""

GO = """package main

import (
    "fmt"
    "example.com/app/util"
)

// Server handles requests.
type Server struct {
    Name string
}

type Handler interface {
    Serve(w int) error
}

type ID int

func (s *Server) Start(port int) error {
    return nil
}

func NewServer(name string) *Server { return &Server{} }
"""

GO_UTIL = "package util\n\n// Clamp limits a value.\nfunc Clamp(v int) int { return v }\n"


def by_name(symbols):
    return {s.qualified: s for s in symbols}


# ---------- parsers ----------

def test_python_symbols_are_exact_and_skip_nested_functions():
    syms = by_name(extract_symbols("python", PY))
    assert set(syms) == {"User", "User.__init__", "User.save", "make_user", "outer"}
    assert syms["User"].kind == "class" and syms["User"].doc == "A user account."
    assert syms["User.save"].kind == "method" and syms["User.save"].signature == "async def save(self)"
    assert syms["make_user"].kind == "function" and syms["make_user"].doc == "Create a user."
    assert syms["User"].line == 6 and syms["User"].end_line == 12  # exact range from ast
    assert "return User(name)" in syms["make_user"].snippet


def test_javascript_symbols():
    syms = by_name(extract_symbols("javascript", JS))
    assert {"Repo", "Repo.constructor", "Repo.find", "Repo.create", "Repo.name", "helper",
            "arrow", "handler", "gen"} <= set(syms)
    assert syms["Repo"].kind == "class" and syms["Repo.find"].kind == "method"
    assert syms["arrow"].kind == "function" and syms["handler"].kind == "function"
    assert syms["helper"].signature.startswith("export function helper(a, b)")
    assert syms["Repo"].line == 4 and syms["Repo"].end_line == 9


def test_typescript_symbols():
    syms = by_name(extract_symbols("typescript", TS))
    assert syms["User"].kind == "interface" and syms["Id"].kind == "type" and syms["Color"].kind == "enum"
    assert syms["Shape"].kind == "class" and "Shape.area" in syms
    assert {"Svc", "Svc.run", "Svc.handler", "fn", "NS", "NS.inner"} <= set(syms)
    assert syms["Svc.handler"].kind == "method"  # a class field holding an arrow function


def test_go_symbols_include_receivers_and_doc_comments():
    syms = by_name(extract_symbols("go", GO))
    assert syms["Server"].kind == "struct" and syms["Server"].doc == "Server handles requests."
    assert syms["Handler"].kind == "interface" and syms["ID"].kind == "type"
    assert syms["Server.Start"].kind == "method" and syms["Server.Start"].parent == "Server"
    assert syms["NewServer"].kind == "function" and syms["NewServer"].line == 23


def test_broken_code_does_not_crash_the_parsers():
    assert extract_symbols("python", "def broken(:\n") == []
    partial = by_name(extract_symbols("javascript", "function ok() {}\nfunction broken( {\n"))
    assert "ok" in partial  # tree-sitter recovers what it can
    assert extract_symbols("go", "this is not go") == []


@pytest.mark.parametrize("language,source,expected", [
    ("rust", "pub struct Config {}\npub async fn load() {}\nimpl Config {\n    fn new() {}\n}\n",
     {"Config", "load", "new"}),
    ("java", "public class Billing {\n  public int total(int a) {\n    return a;\n  }\n}\n",
     {"Billing", "total"}),
    ("ruby", "module Shop\n  class Cart\n    def add(item)\n    end\n  end\nend\n", {"Shop", "Cart", "add"}),
    ("php", "<?php\nclass Mailer {\n  public function send($a) {}\n}\n", {"Mailer", "send"}),
    ("kotlin", "class Repo {\n  fun load(): Int = 1\n}\n", {"Repo", "load"}),
    ("csharp", "public class Svc {\n  public async Task Run(int a) {\n  }\n}\n", {"Svc", "Run"}),
])
def test_pattern_based_languages(language, source, expected):
    assert expected <= {s.name for s in extract_symbols(language, source)}


def test_language_detection():
    assert [language_for(p) for p in ("a.py", "b.tsx", "c.mjs", "d.go", "e.md", "Makefile")] == \
        ["python", "tsx", "javascript", "go", None, None]


def test_import_extraction():
    assert set(extract_imports("python", PY)) >= {"os", ".util", ".util.helper", "app", "app.util"}
    assert extract_imports("javascript", JS) == ["fs", "./util", "./other"]
    assert extract_imports("go", GO) == ["fmt", "example.com/app/util"]
    assert extract_imports("typescript", "export * from './a';\nconst m = await import('./b');") == ["./a", "./b"]


def test_import_resolution_rules():
    files = {"app/models.py", "app/util.py", "app/__init__.py", "src/lib/core.py",
             "web/a.ts", "web/b/index.ts", "web/c.js", "svc/main.go", "svc/util/util.go", "svc/util/util_test.go"}
    assert resolve_import("python", "app/models.py", ".util", files) == {"app/util.py"}
    assert resolve_import("python", "app/models.py", "app.util", files) == {"app/util.py"}
    assert resolve_import("python", "x.py", "lib.core", files) == {"src/lib/core.py"}  # src/ layout
    assert resolve_import("python", "app/models.py", "os", files) == set()
    assert resolve_import("typescript", "web/x.ts", "./a", files) == {"web/a.ts"}
    assert resolve_import("typescript", "web/x.ts", "./b", files) == {"web/b/index.ts"}
    assert resolve_import("typescript", "web/x.ts", "./c.js", files) == {"web/c.js"}
    assert resolve_import("typescript", "web/x.ts", "react", files) == set()
    assert resolve_import("go", "svc/main.go", "example.com/app/svc/util", files, "example.com/app") == {"svc/util/util.go"}
    assert resolve_import("go", "svc/main.go", "fmt", files, "example.com/app") == set()


# ---------- the index ----------

@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    for rel, text in {
        "app/__init__.py": "", "app/models.py": PY, "app/util.py": "def helper():\n    '''Help.'''\n",
        "web/repo.js": JS, "web/util.js": "export const util = () => 1;\n", "web/other.js": "x = 1\n",
        "web/shape.ts": TS, "go.mod": "module example.com/app\n\ngo 1.22\n",
        "main.go": GO, "util/util.go": GO_UTIL,
        "node_modules/dep/index.js": "function hidden() {}\n", ".env": "SECRET=1\n",
    }.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def index(project, tmp_path):
    return CodeIndex(project, base=tmp_path / "idx")


def test_index_skips_dependencies_and_finds_languages(index):
    changed, removed = index.refresh()
    assert changed == 9 and removed == 0
    assert "node_modules/dep/index.js" not in index.all_paths()
    assert index.languages() == {"javascript": 3, "python": 3, "go": 2, "typescript": 1}
    assert not index.find_definition("hidden")


def test_refresh_is_incremental_and_persistent(project, tmp_path):
    first = CodeIndex(project, base=tmp_path / "idx")
    assert first.refresh()[0] == 9
    assert first.refresh() == (0, 0)  # nothing changed
    (project / "app/util.py").write_text("def helper():\n    pass\n\ndef extra():\n    pass\n", encoding="utf-8")
    (project / "web/other.js").unlink()
    assert first.refresh() == (1, 1)
    assert first.find_definition("extra")
    second = CodeIndex(project, base=tmp_path / "idx")  # a new process reuses the saved index
    assert second.refresh() == (0, 0) and second.find_definition("extra")


def test_outline_definition_and_search(index):
    outline = index.outline("app/models.py")
    assert [s.qualified for s in outline] == ["User", "User.__init__", "User.save", "make_user", "outer"]
    assert [h.path for h in index.find_definition("make_user")] == ["app/models.py"]
    assert [h.symbol.qualified for h in index.find_definition("User.save")] == ["User.save"]
    assert index.find_definition("user")[0].symbol.name == "User"  # case-insensitive fallback
    assert index.find_definition("DoesNotExist") == []
    assert index.search_symbols("serve")[0].symbol.name == "Server"  # prefix match ranks first
    assert index.search_symbols("zzzz") == [] and index.search_symbols("") == []


def test_find_code_by_description(index):
    top = [h.symbol.qualified for h in index.find_code("create a user account")][:3]
    assert "User" in top or "make_user" in top
    assert any(h.symbol.name == "Server" for h in index.find_code("server handles requests"))
    assert any(h.symbol.name == "Clamp" for h in index.find_code("limits a value"))
    assert index.find_code("zebra giraffe") == []


def test_related_files_across_languages(index):
    imported, importers = index.related("app/models.py")
    assert imported == ["app/__init__.py", "app/util.py"] and importers == []
    assert index.related("app/util.py")[1] == ["app/models.py"]
    assert index.related("web/repo.js")[0] == ["web/other.js", "web/util.js"]
    assert "web/repo.js" in index.related("web/util.js")[1]
    assert index.related("main.go")[0] == ["util/util.go"]  # via the module path in go.mod
    assert index.related("util/util.go")[1] == ["main.go"]


def test_concurrent_refresh_is_safe(index):
    errors = []

    def work():
        try:
            for _ in range(3):
                index.refresh()
                index.find_definition("User")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []


# ---------- the tools ----------

@pytest.fixture
def tools(project, tmp_path):
    built = build_tools(Workspace(project), lambda c, t, r: None, index=CodeIndex(project, base=tmp_path / "i2"))
    return {t.name: t for t in built}


def test_tools_are_registered_read_only_and_parallel_safe(tools):
    names = {"project_map", "code_outline", "find_definition", "find_references", "search_symbols",
             "find_code", "related_files"}
    assert names <= set(tools) and names <= READ_ONLY_TOOLS
    assert all(tools[n].read_only and tools[n].untrusted for n in names)


def test_without_an_index_the_code_tools_are_absent(project):
    assert "code_outline" not in {t.name for t in build_tools(Workspace(project), lambda c, t, r: None)}


def test_code_outline_tool_output(tools):
    out = tools["code_outline"].handler({"path": "app/models.py"})
    assert out.startswith("app/models.py (python, 5 symbols)")
    assert "class     User" in out and "method    save" in out and "L11-12" in out
    assert "not an indexed source file" in tools["code_outline"].handler({"path": "go.mod"})
    assert "no functions" in tools["code_outline"].handler({"path": "web/other.js"})


def test_find_definition_and_symbol_tools(tools):
    assert "app/models.py:14" in tools["find_definition"].handler({"name": "make_user"})
    assert "no definition" in tools["find_definition"].handler({"name": "nothing_here"})
    assert "Server" in tools["search_symbols"].handler({"query": "serv"})
    assert "no symbols" in tools["search_symbols"].handler({"query": "qqqqq"})
    assert "Clamp" in tools["find_code"].handler({"query": "limit a value"})


def test_find_references_marks_definitions(tools):
    out = tools["find_references"].handler({"name": "make_user"})
    assert "app/models.py:14" in out and "(definition)" in out
    assert "no references" in tools["find_references"].handler({"name": "zzzunused"})
    with pytest.raises(Exception, match="plain identifier"):
        tools["find_references"].handler({"name": "a b; rm"})
    assert "app/models.py" in tools["find_references"].handler({"name": "User", "glob": "*.py"})


def test_related_files_and_project_map_tools(tools):
    assert "imported by: app/models.py" in tools["related_files"].handler({"path": "app/util.py"})
    assert "not an indexed" in tools["related_files"].handler({"path": "go.mod"})
    overview = tools["project_map"].handler({})
    assert "python 3" in overview and "go 2" in overview and "main.go" in overview
    assert "app/" in overview and "most symbols" in overview


def test_paths_outside_the_project_are_refused(tools):
    with pytest.raises(Exception, match="outside"):
        tools["code_outline"].handler({"path": str(Path("C:/Windows/system.ini"))})
