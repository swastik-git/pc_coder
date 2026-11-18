"""Coding tools exposed to the model. Each tool is a ToolDef with a JSON schema."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pcoder.agent.loop import ToolDef
from pcoder.approval import classify
from pcoder.codeintel.index import CodeIndex
from pcoder.codeintel.semantic import SemanticSearch
from pcoder.jobs import JobError, JobManager
from pcoder.lsp import LspManager
from pcoder.skills import list_skills, read_skill
from pcoder.tools import context, documents, git, langs, testing, web
from pcoder.tools.code import CodeTools
from pcoder.tools.lsptools import ACTIONS, LspTools
from pcoder.tools.process import run_command
from pcoder.tools.todo import TodoStore
from pcoder.tools.vision import ImageAnalyzer
from pcoder.tools.workspace import Workspace, WorkspaceError, cap_output, is_denied_name

# Tools whose output comes from files, commands or the web; the loop fences these.
UNTRUSTED_OUTPUT_TOOLS = {
    "read_file", "search_content", "find_files", "list_dir", "run_tests", "git_status",
    "git_diff", "git_log", "git_blame", "run_shell", "web_search", "web_fetch",
    "recall_context", "read_context_chunk", "project_map", "code_outline", "find_definition",
    "find_references", "search_symbols", "find_code", "related_files", "project_info",
    "dispatch_agent", "run_background", "list_jobs", "job_output", "stop_job", "read_document",
    "analyze_image", "lsp",
}  # load_skill is deliberately absent: skills are the user's own words, not outside content

# The only tools plan mode allows: reading, searching, asking, and the todo list.
READ_ONLY_TOOLS = frozenset({
    "read_file", "list_dir", "find_files", "search_content", "git_status", "git_diff", "git_log",
    "git_blame", "web_search", "web_fetch", "todo_read", "todo_write", "ask_user",
    "recall_context", "read_context_chunk", "project_map", "code_outline", "find_definition",
    "find_references", "search_symbols", "find_code", "related_files", "project_info",
    "dispatch_agent", "dispatch_agent_background", "agent_status", "list_jobs", "job_output",
    "load_skill", "read_document", "analyze_image", "lsp",
})

# Read-only tools that may run in parallel with each other (the loop batches them).
PARALLEL_SAFE_TOOLS = {
    "read_file", "list_dir", "find_files", "search_content", "git_status", "git_diff", "git_log",
    "git_blame", "web_search", "web_fetch", "todo_read", "recall_context", "read_context_chunk",
    "project_map", "code_outline", "find_definition", "find_references", "search_symbols",
    "find_code", "related_files", "project_info", "list_jobs", "job_output", "load_skill",
    "read_document", "lsp",
}
# A foreground command that just waits (sleep 60, timeout /t 90) blocks the whole turn.
LONG_WAIT = re.compile(r"(?:^|[;&|]\s*)(?:sleep\s+(\d+)|timeout\s+/t\s+(\d+))", re.IGNORECASE)
MAX_FOREGROUND_WAIT = 30

SHELL_TIMEOUT = 600
READ_CHAR_CAP = 50_000
# A privileged program at a command position: the start, after ; & | newline ` ( or $(, behind
# harmless wrappers (env, nohup, time, xargs ...), or as the argument of sh -c / cmd /c / pwsh -c.
_BIN = r"(?:sudo|su|doas|runas|gsudo|psexec)\b"
_WRAPPERS = r"(?:(?:env|command|exec|time|nohup|xargs|nice|stdbuf|call)\s+(?:-\S+\s+|\w+=\S*\s+)*)*"
_POSITION = r"(?:^|[;&|\n`(]|\$\()\s*"
_SHELL_C = r"\b(?:sh|bash|zsh|dash|cmd(?:\.exe)?|powershell(?:\.exe)?|pwsh)\b[^\n]*?\s(?:-c|/c|/k|-command)\s+[\"']?\s*"
PRIVILEGED = re.compile(rf"(?:{_POSITION}|{_SHELL_C}){_WRAPPERS}{_BIN}", re.IGNORECASE)

Approve = Callable[[str, str, str], Awaitable[bool]]  # (command, tier, reason) -> allowed?
Ask = Callable[[str, list[str]], Awaitable[str]]  # (question, options) -> answer


def _schema(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": props, "required": required},
    }


def _shell_output(res) -> str:  # type: ignore[no-untyped-def]
    if res.cancelled:
        return "cancelled by the user; the command and its child processes were stopped"
    if res.timed_out:
        return f"timed out after {SHELL_TIMEOUT}s; the command and its child processes were stopped"
    return cap_output(f"[exit {res.returncode}]\n{res.output}".rstrip())


def build_tools(
    ws: Workspace,
    approve: Approve,
    ask: Ask | None = None,
    todos: TodoStore | None = None,
    archive: Any = None,
    index: CodeIndex | None = None,
    jobs: JobManager | None = None,
    skills_dir: Path | None = None,
    lsp: LspManager | None = None,
    semantic: SemanticSearch | None = None,
    vision: ImageAnalyzer | None = None,
) -> list[ToolDef]:
    todos = todos or TodoStore()

    def read_document(a: dict[str, Any]) -> str:
        target = ws.resolve(a["path"])
        if not target.is_file():
            raise WorkspaceError(f"not a file: {a['path']}")
        return documents.read_document(target, ws.rel(target), a.get("pages"), a.get("sheet"),
                                       int(a.get("offset") or 0))

    async def analyze_image(a: dict[str, Any]) -> str:
        if vision is None:
            return "image analysis is not available here"
        raw = Path(a["path"])
        try:
            target = ws.resolve(a["path"])
        except WorkspaceError:
            # Screenshots often live in Downloads or on the Desktop; allow them after approval,
            # because the image is uploaded to the model provider.
            target = (raw if raw.is_absolute() else ws.root / raw).resolve()
            if is_denied_name(target.name):
                raise
            if not await approve(f"send {target} to the vision model", "danger",
                                 "uploads a file from outside the project"):
                return "denied by user; the image was not sent"
        if not target.is_file():
            raise WorkspaceError(f"not a file: {a['path']}")
        return await asyncio.to_thread(vision.analyze, target, a.get("question"))

    def update_context_tool(a: dict[str, Any]) -> str:
        return context.update_context(ws, a["heading"], a.get("content", ""), bool(a.get("append")))

    lsp_tools = LspTools(ws, lsp) if lsp is not None else None

    def lsp_query(a: dict[str, Any]) -> str:
        return lsp_tools.query(a) if lsp_tools else "language servers are not available here"

    def rename_symbol(a: dict[str, Any]) -> str:
        return lsp_tools.rename(a) if lsp_tools else "language servers are not available here"

    def read_file(a: dict[str, Any]) -> str:
        return cap_output(ws.read_text(a["path"], a.get("start_line"), a.get("end_line")),
                          READ_CHAR_CAP)

    def write_file(a: dict[str, Any]) -> str:
        return ws.write_text(a["path"], a["content"])

    def edit_file(a: dict[str, Any]) -> str:
        return ws.edit_text(a["path"], a["old_string"], a["new_string"],
                            bool(a.get("replace_all", False)))

    def multi_edit(a: dict[str, Any]) -> str:
        edits = [(e["old_string"], e["new_string"]) for e in a["edits"]]
        return ws.apply_edits(a["path"], edits, bool(a.get("replace_all", False)))

    def move_file(a: dict[str, Any]) -> str:
        return ws.move_file(a["source"], a["destination"])

    async def delete_file(a: dict[str, Any]) -> str:
        target = ws.rel(ws.resolve(a["path"]))
        if not await approve(f"delete file {target}", "danger", "deletes a file"):
            return "denied by user; the file was not deleted"
        return ws.delete_file(a["path"])

    def list_dir(a: dict[str, Any]) -> str:
        return ws.list_dir(a.get("path", "."))

    def search_content(a: dict[str, Any]) -> str:
        return ws.search(a["pattern"], a.get("glob", "*"))

    def find_files(a: dict[str, Any]) -> str:
        return ws.find_files(a["pattern"])

    def run_lint(a: dict[str, Any]) -> str:
        target = ws.rel(ws.resolve(a["target"])) if a.get("target") else None
        return langs.run_checks(ws.root, langs.detect_profile(ws.root).lint, target)

    def run_build(a: dict[str, Any]) -> str:
        return langs.run_checks(ws.root, langs.detect_profile(ws.root).build)

    def project_info(a: dict[str, Any]) -> str:
        return langs.describe(ws.root)

    def run_tests(a: dict[str, Any]) -> str:
        target = ws.rel(ws.resolve(a["target"])) if a.get("target") else None
        return testing.run_tests(ws.root, target, a.get("runner"))

    def git_status(a: dict[str, Any]) -> str:
        return git.status(ws)

    def git_diff(a: dict[str, Any]) -> str:
        return git.diff(ws, a.get("path"))

    def git_log(a: dict[str, Any]) -> str:
        return git.log(ws, a.get("count", 20), a.get("path"))

    def git_blame(a: dict[str, Any]) -> str:
        return git.blame(ws, a["path"], a.get("start_line"), a.get("end_line"))

    def todo_write(a: dict[str, Any]) -> str:
        return todos.write(a["todos"])

    def todo_read(a: dict[str, Any]) -> str:
        return todos.read()

    def recall_context(a: dict[str, Any]) -> str:
        if archive is None:
            return "no archive is available"
        return archive.recall(a["query"])

    def read_context_chunk(a: dict[str, Any]) -> str:
        if archive is None:
            return "no archive is available"
        return archive.read_chunk(int(a["id"]))

    async def run_background(a: dict[str, Any]) -> str:
        if jobs is None:
            return "background jobs are not available here"
        cmd = a["command"].strip()
        if not cmd:
            raise WorkspaceError("empty command")
        if PRIVILEGED.search(cmd):
            return "refused: privileged commands (sudo/su/doas/runas) are not allowed"
        tier, reason = classify(cmd)
        if tier != "auto" and not await approve(cmd, tier, reason):
            return "denied by user; do not retry this command, try another approach"
        try:
            job = jobs.start(cmd, float(a["timeout_minutes"]) * 60 if a.get("timeout_minutes") else None)
        except JobError as exc:
            return f"Error: {exc}"
        return (f"started {job.id} (pid {job.pid}): {cmd}\n"
                f"use job_output {job.id} to read its output, stop_job {job.id} to stop it")

    def list_jobs(a: dict[str, Any]) -> str:
        return jobs.describe() if jobs else "background jobs are not available here"

    def job_output(a: dict[str, Any]) -> str:
        if jobs is None:
            return "background jobs are not available here"
        try:
            return jobs.output(a["id"], int(a.get("lines", 40)))
        except JobError as exc:
            return f"Error: {exc}"

    def stop_job(a: dict[str, Any]) -> str:
        if jobs is None:
            return "background jobs are not available here"
        try:
            return jobs.stop(a["id"])
        except JobError as exc:
            return f"Error: {exc}"

    def load_skill(a: dict[str, Any]) -> str:
        text = read_skill(str(a["name"]), skills_dir) if skills_dir else None
        if text is None:
            known = ", ".join(list_skills(skills_dir)) if skills_dir else "none"
            return f"no skill named {a['name']!r}. Available: {known or 'none'}"
        return text

    code = CodeTools(ws, index, semantic) if index is not None else None

    def code_outline(a: dict[str, Any]) -> str:
        return code.outline(a["path"]) if code else "code index unavailable"

    def find_definition(a: dict[str, Any]) -> str:
        return code.definition(a["name"]) if code else "code index unavailable"

    def find_references(a: dict[str, Any]) -> str:
        return code.references(a["name"], a.get("glob", "*")) if code else "code index unavailable"

    def search_symbols(a: dict[str, Any]) -> str:
        return code.symbols(a["query"]) if code else "code index unavailable"

    def find_code(a: dict[str, Any]) -> str:
        return code.find_code(a["query"]) if code else "code index unavailable"

    def related_files(a: dict[str, Any]) -> str:
        return code.related(a["path"]) if code else "code index unavailable"

    def project_map(a: dict[str, Any]) -> str:
        return code.project_map() if code else "code index unavailable"

    async def ask_user(a: dict[str, Any]) -> str:
        if ask is None:
            return "asking the user is not available here; make a reasonable choice and say so"
        return await ask(a["question"], list(a.get("options") or []))

    async def run_shell(a: dict[str, Any]) -> str:
        cmd = a["command"].strip()
        if not cmd:
            raise WorkspaceError("empty command")
        if PRIVILEGED.search(cmd):
            return "refused: privileged commands (sudo/su/doas/runas) are not allowed"
        wait = LONG_WAIT.search(cmd)
        if wait and int(wait.group(1) or wait.group(2)) > MAX_FOREGROUND_WAIT:
            return (f"refused: waiting more than {MAX_FOREGROUND_WAIT} s in the foreground blocks "
                    "everything. Start long-running processes with run_background instead.")
        tier, reason = classify(cmd)
        if tier != "auto" and not await approve(cmd, tier, reason):
            return "denied by user; do not retry this command, try another approach"
        res = await asyncio.to_thread(run_command, cmd, str(ws.root), SHELL_TIMEOUT, shell=True)
        return _shell_output(res)

    def web_search(a: dict[str, Any]) -> str:
        return web.search(a["query"], a.get("max_results", 5))

    def web_fetch(a: dict[str, Any]) -> str:
        return web.fetch_page(a["url"])

    path_prop = {"type": "string"}
    all_prop = {"type": "boolean", "description": "change every occurrence (renames)"}
    num = {"type": "integer"}
    text = {"type": "string"}
    tools = [
        ToolDef("read_file", _schema(
            "read_file", "Read a text file with line numbers; page with start_line/end_line.",
            {"path": path_prop, "start_line": num, "end_line": num}, ["path"]), read_file),
        ToolDef("write_file", _schema(
            "write_file", "Create or overwrite a file. Prefer edit_file for existing files.",
            {"path": path_prop, "content": text}, ["path", "content"]), write_file),
        ToolDef("edit_file", _schema(
            "edit_file", "Replace old_string with new_string; it must match uniquely "
            "(small whitespace differences are tolerated).",
            {"path": path_prop, "old_string": text, "new_string": text, "replace_all": all_prop},
            ["path", "old_string", "new_string"]), edit_file),
        ToolDef("multi_edit", _schema(
            "multi_edit", "Several edits to one file, in order; all or nothing.",
            {"path": path_prop,
             "edits": {"type": "array", "items": {
                 "type": "object",
                 "properties": {"old_string": text, "new_string": text},
                 "required": ["old_string", "new_string"]}},
             "replace_all": all_prop},
            ["path", "edits"]), multi_edit),
        ToolDef("move_file", _schema(
            "move_file", "Move or rename a file.",
            {"source": path_prop, "destination": path_prop}, ["source", "destination"]), move_file),
        ToolDef("delete_file", _schema(
            "delete_file", "Delete a file (needs approval).", {"path": path_prop}, ["path"]),
            delete_file),
        ToolDef("list_dir", _schema("list_dir", "List a directory.", {"path": path_prop}, []),
                list_dir),
        ToolDef("find_files", _schema(
            "find_files", "Find files by glob, e.g. '*.go' or 'src/**/*.ts'.",
            {"pattern": text}, ["pattern"]), find_files),
        ToolDef("search_content", _schema(
            "search_content", "Regex search over text files; optional glob. Returns file:line.",
            {"pattern": text, "glob": text}, ["pattern"]), search_content),
        ToolDef("run_tests", _schema(
            "run_tests", "Run the project's tests (runner auto-detected, or set runner). "
            "Optional target: file, package or test name.",
            {"target": text, "runner": text}, []), run_tests),
        ToolDef("run_lint", _schema(
            "run_lint", "Run the project's linters and type checks (ruff/flake8/mypy, eslint/tsc/"
            "package scripts, go vet/gofmt, cargo clippy/fmt). Optional target path.",
            {"target": text}, []), run_lint),
        ToolDef("run_build", _schema(
            "run_build", "Build the project (npm run build, go build, cargo build, mvn, gradle, "
            "dotnet).", {}, []), run_build),
        ToolDef("project_info", _schema(
            "project_info", "Which test, lint and build commands this project supports.", {}, []),
            project_info),
        ToolDef("run_shell", _schema(
            "run_shell", "Run a shell command in the project (cmd.exe on Windows). "
            "Dangerous commands need approval.", {"command": text}, ["command"]), run_shell),
        ToolDef("git_status", _schema("git_status", "Working-tree status.", {}, []), git_status),
        ToolDef("git_diff", _schema(
            "git_diff", "Uncommitted changes, optional path.", {"path": path_prop}, []), git_diff),
        ToolDef("git_log", _schema(
            "git_log", "Recent commits, optional path.", {"count": num, "path": path_prop}, []),
            git_log),
        ToolDef("git_blame", _schema(
            "git_blame", "Last change for each line of a file.",
            {"path": path_prop, "start_line": num, "end_line": num}, ["path"]), git_blame),
        ToolDef("web_search", _schema(
            "web_search", "Search the web.", {"query": text, "max_results": num}, ["query"]),
            web_search),
        ToolDef("web_fetch", _schema(
            "web_fetch", "Fetch a public web page as text.", {"url": text}, ["url"]), web_fetch),
        ToolDef("todo_write", _schema(
            "todo_write", "Replace the task list.",
            {"todos": {"type": "array", "items": {
                "type": "object",
                "properties": {"text": text,
                               "status": {"type": "string",
                                          "enum": ["pending", "in_progress", "done"]}},
                "required": ["text", "status"]}}}, ["todos"]), todo_write),
        ToolDef("todo_read", _schema("todo_read", "Show the task list.", {}, []), todo_read),
        ToolDef("ask_user", _schema(
            "ask_user", "Ask the user a question when the choice is theirs.",
            {"question": text, "options": {"type": "array", "items": text}}, ["question"]),
            ask_user),
        ToolDef("recall_context", _schema(
            "recall_context", "Search earlier conversation that was summarised away.",
            {"query": text}, ["query"]), recall_context),
        ToolDef("read_context_chunk", _schema(
            "read_context_chunk", "Read one archived message in full (id from recall_context).",
            {"id": num}, ["id"]), read_context_chunk),
    ]
    if skills_dir is not None and list_skills(skills_dir):
        tools.append(ToolDef("load_skill", _schema(
            "load_skill", "Load one of the user's own playbooks by name (see the list in the "
            "system prompt).", {"name": text}, ["name"]), load_skill))
    if jobs is not None:
        tools += [
            ToolDef("run_background", _schema(
                "run_background", "Start a long-running command (dev server, watcher, slow "
                "tests) without waiting for it. Returns a job id.",
                {"command": text, "timeout_minutes": num}, ["command"]), run_background),
            ToolDef("list_jobs", _schema("list_jobs", "List background jobs and their status.", {}, []),
                    list_jobs),
            ToolDef("job_output", _schema(
                "job_output", "Recent output of a background job.", {"id": text, "lines": num},
                ["id"]), job_output),
            ToolDef("stop_job", _schema("stop_job", "Stop a background job.", {"id": text}, ["id"]),
                    stop_job),
        ]
    if index is not None:
        tools += [
            ToolDef("project_map", _schema(
                "project_map", "Overview: languages, folders, entry points, busiest files.", {}, []),
                project_map),
            ToolDef("code_outline", _schema(
                "code_outline", "Functions, classes and types in a file with line numbers "
                "(Python, JS/TS, Go, and more). Cheaper than reading the file.",
                {"path": path_prop}, ["path"]), code_outline),
            ToolDef("find_definition", _schema(
                "find_definition", "Where a function, class or type is defined. "
                "Accepts name or Class.method.", {"name": text}, ["name"]), find_definition),
            ToolDef("find_references", _schema(
                "find_references", "Every use of an identifier (whole-word match), marking "
                "definitions. Optional glob.", {"name": text, "glob": text}, ["name"]),
                find_references),
            ToolDef("search_symbols", _schema(
                "search_symbols", "Find symbols by (part of) a name, e.g. 'parse' or 'UserRepo'.",
                {"query": text}, ["query"]), search_symbols),
            ToolDef("find_code", _schema(
                "find_code", "Find code by describing it, e.g. 'retry with backoff' or 'jwt "
                "verification'. Ranks functions and types.", {"query": text}, ["query"]), find_code),
            ToolDef("related_files", _schema(
                "related_files", "Local files a file imports, and files that import it.",
                {"path": path_prop}, ["path"]), related_files),
        ]
    tools += [
        ToolDef("read_document", _schema(
            "read_document", "Read a PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), "
            "OpenDocument, RTF or Jupyter file as text. Page with offset; pages='2-5' for PDFs; "
            "sheet='Name' for Excel.",
            {"path": path_prop, "pages": text, "sheet": text, "offset": num}, ["path"]),
            read_document),
        ToolDef("update_context", _schema(
            "update_context", "Save a short lasting fact about this project (commands, conventions, "
            "layout) under a heading in PCODER.md, which is loaded into every new conversation. "
            "Empty content removes the section. Keep it brief; never store secrets.",
            {"heading": text, "content": text,
             "append": {"type": "boolean", "description": "add to the section instead of replacing"}},
            ["heading", "content"]), update_context_tool),
    ]
    if vision is not None:
        tools.append(ToolDef("analyze_image", _schema(
            "analyze_image", "Look at an image (screenshot, diagram, UI mock-up, photo of an error) "
            "and answer a question about it. Uses a separate vision model.",
            {"path": path_prop, "question": text}, ["path"]), analyze_image))
    if lsp is not None and lsp.installed():
        pos = {"path": path_prop, "line": {"type": "integer", "description": "1-based line"},
               "symbol": {"type": "string", "description": "identifier on that line (preferred "
                          "over column)"}, "column": {"type": "integer", "description": "1-based"},
               "occurrence": {"type": "integer", "description": "which match of symbol on the line"}}
        tools += [
            ToolDef("lsp", _schema(
                "lsp", "Ask the language server (types and real symbol resolution): action "
                "hover (type and docs), definition, type_definition, implementation, references, "
                "symbols (outline of path), diagnostics (errors in path). Always give path; position "
                "actions also need line and symbol. More precise than "
                "find_references, which matches text.",
                {**pos, "action": {"type": "string", "enum": list(ACTIONS)},
                 "query": {"type": "string", "description": "only for action=symbols without a "
                           "path: search the whole project"}},
                ["action", "path"]), lsp_query),
            ToolDef("rename_symbol", _schema(
                "rename_symbol", "Rename a symbol everywhere using the language server (updates "
                "all references across files). Position as for lsp. preview=true only lists files.",
                {**pos, "new_name": {"type": "string"}, "preview": {"type": "boolean"}},
                ["path", "line", "new_name"]), rename_symbol),
        ]
    for tool in tools:
        tool.untrusted = tool.name in UNTRUSTED_OUTPUT_TOOLS
        tool.read_only = tool.name in PARALLEL_SAFE_TOOLS
    return tools
