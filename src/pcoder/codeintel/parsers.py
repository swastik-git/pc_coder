"""Symbol and import extraction.

Python uses the standard `ast` module (exact). JavaScript, TypeScript and Go use tree-sitter
grammars (exact, tolerant of syntax errors). A few other languages use light line patterns,
which are approximate (the end line of a symbol is not known).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

SNIPPET_LINES = 40  # body preview used when searching by description
SNIPPET_CHARS = 2000
SIG_CHARS = 160

EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust", ".java": "java", ".kt": "kotlin", ".cs": "csharp", ".rb": "ruby", ".php": "php",
}


@dataclass
class Symbol:
    name: str
    kind: str  # function, method, class, interface, type, enum, struct, trait, module
    line: int
    end_line: int
    signature: str
    parent: str = ""
    doc: str = ""
    snippet: str = ""

    @property
    def qualified(self) -> str:
        return f"{self.parent}.{self.name}" if self.parent else self.name


def language_for(path: str) -> str | None:
    dot = path.rfind(".")
    return EXTENSIONS.get(path[dot:].lower()) if dot >= 0 else None


def _snippet(lines: list[str], start: int, end: int) -> str:
    body = lines[start - 1: min(end, start - 1 + SNIPPET_LINES)]
    return "\n".join(ln.rstrip() for ln in body)[:SNIPPET_CHARS]


def _sig(line: str) -> str:
    return line.strip().rstrip("{").rstrip(":").strip()[:SIG_CHARS]


# ----------------------------------------------------------------------- Python

def _python_symbols(source: str, lines: list[str]) -> list[Symbol]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    out: list[Symbol] = []

    def visit(body: list[ast.stmt], parent: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                kind = "class"
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                kind = "method" if parent else "function"
            else:
                continue
            end = getattr(node, "end_lineno", node.lineno) or node.lineno
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            out.append(Symbol(node.name, kind, node.lineno, end, _sig(lines[node.lineno - 1]), parent,
                              doc[0][:SIG_CHARS] if doc else "", _snippet(lines, node.lineno, end)))
            if isinstance(node, ast.ClassDef):
                visit(node.body, node.name)

    visit(tree.body, "")
    return out


def _python_imports(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    specs: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            specs += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            # "from pkg import name" may import the submodule pkg/name.py, so list both.
            base = "." * node.level + (node.module + "." if node.module else "")
            specs.append("." * node.level + (node.module or ""))
            specs += [base + a.name for a in node.names if a.name != "*"]
    return specs


# ------------------------------------------------------------------- tree-sitter

@lru_cache(maxsize=8)
def _parser(language: str) -> Any:
    from tree_sitter import Language, Parser

    if language == "javascript":
        import tree_sitter_javascript as mod
        lang = mod.language()
    elif language in ("typescript", "tsx"):
        import tree_sitter_typescript as ts_mod
        lang = ts_mod.language_tsx() if language == "tsx" else ts_mod.language_typescript()
    elif language == "go":
        import tree_sitter_go as go_mod
        lang = go_mod.language()
    else:
        raise ValueError(language)
    return Parser(Language(lang))


def tree_sitter_available(language: str) -> bool:
    try:
        _parser(language)
    except Exception:  # noqa: BLE001 - missing grammar package: fall back to patterns
        return False
    return True


def _text(node: Any) -> str:
    return node.text.decode("utf-8", errors="replace") if node is not None else ""


def _name(node: Any) -> str:
    return _text(node.child_by_field_name("name"))


JS_CONTAINERS = {"program", "export_statement", "class_body", "ambient_declaration",
                 "internal_module", "module", "statement_block"}
JS_FUNCTION_VALUES = {"arrow_function", "function_expression", "function", "generator_function"}


def _js_symbols(language: str, source: str, lines: list[str]) -> list[Symbol]:
    tree = _parser(language).parse(source.encode("utf-8"))
    out: list[Symbol] = []

    def add(node: Any, name: str, kind: str, parent: str) -> None:
        start, end = node.start_point.row + 1, node.end_point.row + 1
        out.append(Symbol(name, kind, start, end, _sig(lines[start - 1]), parent, "",
                          _snippet(lines, start, end)))

    def visit(node: Any, parent: str, top: bool) -> None:
        for child in node.children:
            t = child.type
            if t in ("function_declaration", "generator_function_declaration"):
                add(child, _name(child), "function", parent)
            elif t in ("class_declaration", "abstract_class_declaration"):
                name = _name(child)
                add(child, name, "class", parent)
                body = child.child_by_field_name("body")
                if body is not None:
                    visit(body, name, False)
            elif t in ("method_definition", "method_signature", "abstract_method_signature"):
                add(child, _name(child), "method", parent)
            elif t in ("interface_declaration", "type_alias_declaration", "enum_declaration"):
                kind = {"interface_declaration": "interface", "enum_declaration": "enum"}.get(t, "type")
                add(child, _name(child), kind, parent)
            elif t in ("lexical_declaration", "variable_declaration") and top:
                for decl in child.children:
                    value = decl.child_by_field_name("value") if decl.type == "variable_declarator" else None
                    if value is not None and value.type in JS_FUNCTION_VALUES | {"class"}:
                        add(child, _name(decl), "class" if value.type == "class" else "function", parent)
            elif t in ("public_field_definition", "field_definition"):
                value = child.child_by_field_name("value")
                if value is not None and value.type in JS_FUNCTION_VALUES:
                    add(child, _text(child.child_by_field_name("name") or
                                     child.child_by_field_name("property")), "method", parent)
            elif t in JS_CONTAINERS:
                name = _name(child) if t == "internal_module" else ""
                if name:
                    add(child, name, "module", parent)
                visit(child, name or parent, top)
            elif t == "expression_statement":
                visit(child, parent, top)

    visit(tree.root_node, "", True)
    return out


def _js_imports(source: str) -> list[str]:
    specs = re.findall(r"""(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]""", source)
    specs += re.findall(r"""require\(\s*['"]([^'"]+)['"]\s*\)""", source)
    specs += re.findall(r"""import\(\s*['"]([^'"]+)['"]\s*\)""", source)
    return list(dict.fromkeys(specs))


def _go_symbols(source: str, lines: list[str]) -> list[Symbol]:
    tree = _parser("go").parse(source.encode("utf-8"))
    out: list[Symbol] = []

    def doc_above(row: int) -> str:
        i = row - 1  # row is 0-based; the line above is lines[row - 1]
        collected: list[str] = []
        while i >= 0 and lines[i].strip().startswith("//"):
            collected.append(lines[i].strip()[2:].strip())
            i -= 1
        return (collected[-1] if collected else "")[:SIG_CHARS]

    for node in tree.root_node.children:
        start, end = node.start_point.row + 1, node.end_point.row + 1
        if node.type == "function_declaration":
            out.append(Symbol(_name(node), "function", start, end, _sig(lines[start - 1]), "",
                              doc_above(node.start_point.row), _snippet(lines, start, end)))
        elif node.type == "method_declaration":
            receiver = _text(node.child_by_field_name("receiver"))
            found = re.findall(r"\*?\s*(\w+)\s*(?:\[[^\]]*\])?\s*\)", receiver)
            out.append(Symbol(_name(node), "method", start, end, _sig(lines[start - 1]),
                              found[-1] if found else "", doc_above(node.start_point.row),
                              _snippet(lines, start, end)))
        elif node.type == "type_declaration":
            for spec in node.children:
                if spec.type != "type_spec":
                    continue
                kind_node = spec.child_by_field_name("type")
                kind = {"struct_type": "struct", "interface_type": "interface"}.get(
                    kind_node.type if kind_node is not None else "", "type")
                s2, e2 = spec.start_point.row + 1, spec.end_point.row + 1
                out.append(Symbol(_name(spec), kind, s2, e2, _sig(lines[s2 - 1]), "",
                                  doc_above(node.start_point.row), _snippet(lines, s2, e2)))
    return out


def _go_imports(source: str) -> list[str]:
    specs: list[str] = []
    for block in re.findall(r"import\s*\((.*?)\)", source, re.DOTALL):
        specs += re.findall(r'"([^"]+)"', block)
    specs += re.findall(r'^\s*import\s+(?:\w+\s+)?"([^"]+)"', source, re.MULTILINE)
    return list(dict.fromkeys(specs))


# ---------------------------------------------------------------- pattern-based

_PATTERNS: dict[str, list[tuple[re.Pattern[str], str, int]]] = {
    "rust": [
        (re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+)*fn\s+(\w+)"), "function", 1),
        (re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(struct|enum|trait|mod)\s+(\w+)"), "", 2),
    ],
    "java": [
        (re.compile(r"^\s*(?:(?:public|private|protected|static|final|abstract|sealed)\s+)*"
                    r"(class|interface|enum|record)\s+(\w+)"), "", 2),
        (re.compile(r"^\s*(?:(?:public|private|protected|static|final|abstract|synchronized)\s+)+"
                    r"[\w<>\[\],.? ]+\s+(\w+)\s*\([^;]*$"), "method", 1),
    ],
    "kotlin": [
        (re.compile(r"^\s*(?:(?:public|private|internal|open|data|sealed|abstract)\s+)*"
                    r"(class|interface|object)\s+(\w+)"), "", 2),
        (re.compile(r"^\s*(?:(?:public|private|internal|override|suspend|inline)\s+)*fun\s+(?:<[^>]+>\s*)?(?:\w+\.)?(\w+)"),
         "function", 1),
    ],
    "csharp": [
        (re.compile(r"^\s*(?:(?:public|private|protected|internal|static|sealed|abstract|partial)\s+)*"
                    r"(class|interface|enum|struct|record)\s+(\w+)"), "", 2),
        (re.compile(r"^\s*(?:(?:public|private|protected|internal|static|virtual|override|async|abstract)\s+)+"
                    r"[\w<>\[\],.? ]+\s+(\w+)\s*\([^;]*$"), "method", 1),
    ],
    "ruby": [
        (re.compile(r"^\s*(class|module)\s+([A-Z]\w*)"), "", 2),
        (re.compile(r"^\s*def\s+(?:self\.)?(\w+[?!=]?)"), "function", 1),
    ],
    "php": [
        (re.compile(r"^\s*(?:abstract\s+|final\s+)?(class|interface|trait)\s+(\w+)"), "", 2),
        (re.compile(r"^\s*(?:(?:public|private|protected|static|abstract|final)\s+)*function\s+(\w+)"),
         "function", 1),
    ],
}


def _pattern_symbols(language: str, lines: list[str]) -> list[Symbol]:
    out: list[Symbol] = []
    for number, line in enumerate(lines, 1):
        for pattern, fixed_kind, group in _PATTERNS.get(language, []):
            m = pattern.match(line)
            if not m:
                continue
            kind = fixed_kind or m.group(1)
            if kind == "mod":
                kind = "module"
            out.append(Symbol(m.group(group), kind, number, number, _sig(line), "", "",
                              _snippet(lines, number, number + SNIPPET_LINES)))
            break
    return out


# -------------------------------------------------------------------- public API

def extract_symbols(language: str, source: str) -> list[Symbol]:
    lines = source.splitlines()
    if language == "python":
        return _python_symbols(source, lines)
    if language in ("javascript", "typescript", "tsx"):
        return _js_symbols(language, source, lines) if tree_sitter_available(language) else []
    if language == "go":
        return _go_symbols(source, lines) if tree_sitter_available("go") else []
    return _pattern_symbols(language, lines)


def extract_imports(language: str, source: str) -> list[str]:
    if language == "python":
        return _python_imports(source)
    if language in ("javascript", "typescript", "tsx"):
        return _js_imports(source)
    if language == "go":
        return _go_imports(source)
    return []
