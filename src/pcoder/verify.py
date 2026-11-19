"""Checks run before the agent may declare a task done.

Files the agent wrote or edited during the current turn are checked with whatever tools are
installed; a check whose tool is missing, or that times out, is skipped (never a failure):

  Python      py_compile, ruff check
  JavaScript  node --check          TypeScript  tsc --noEmit (if tsconfig.json and tsc exist)
  JSON, TOML  parsed in-process     Go          gofmt -e per file, go build ./...
  Rust        cargo check           Ruby        ruby -c        PHP  php -l      Shell  bash -n
  Any         "verify_command" from .pcoder.json, if it is an auto-approved command
"""

from __future__ import annotations

import json
import shutil
import sys
import tomllib
from pathlib import Path

from pcoder.approval import classify
from pcoder.projectinfo import load_project_config
from pcoder.tools.process import CommandResult, run_command
from pcoder.tools.workspace import Workspace, cap_output

CHECK_TIMEOUT = 120
ESLINT_EXTS = {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx"}
ESLINT_CONFIGS = ("eslint.config.js", "eslint.config.mjs", "eslint.config.cjs", "eslint.config.ts",
                  ".eslintrc", ".eslintrc.js", ".eslintrc.cjs", ".eslintrc.json", ".eslintrc.yml",
                  ".eslintrc.yaml")
BUILD_TIMEOUT = 180
MAX_PARSE_BYTES = 2_000_000
# Node reports these for ES-module files it cannot classify; they are not real errors.
NODE_MODULE_NOISE = ("Cannot use import statement outside a module", "Unexpected token 'export'")

SIMPLE_CHECKS: dict[str, list[str]] = {
    ".rb": ["ruby", "-c"],
    ".php": ["php", "-l"],
    ".sh": ["bash", "-n"],
    ".bash": ["bash", "-n"],
}


class ProjectChecker:
    def __init__(self, ws: Workspace) -> None:
        self._ws = ws

    def turn_start(self) -> None:
        self._ws.touched.clear()

    def check(self) -> str | None:
        """Return a problem report for the agent to fix, or None if all checks pass."""
        files = sorted(f for f in self._ws.touched if (self._ws.root / f).is_file())
        if not files:
            return None
        problems: list[str] = []
        for f in files:
            problems += self._check_file(f)
        problems += self._check_python_lint([f for f in files if f.endswith(".py")])
        problems += self._check_eslint([f for f in files if Path(f).suffix.lower() in ESLINT_EXTS])
        problems += self._check_projects(files)
        problems += self._check_configured_command()
        if not problems:
            return None
        return (
            "Your changes did not pass checks. Fix these problems, then finish again:\n"
            + cap_output("\n".join(problems), 4000)
        )

    # ----- per-file checks ----------------------------------------------

    def _check_file(self, rel: str) -> list[str]:
        path = self._ws.root / rel
        ext = path.suffix.lower()
        if ext == ".py":
            problem = _python_syntax_problem(path, rel)
            return [f"py_compile failed for {rel}:\n{problem}"] if problem else []
        if ext in (".js", ".mjs", ".cjs"):
            res = self._run(["node", "--check", rel])
            if _failed(res) and not any(noise in res.output for noise in NODE_MODULE_NOISE):
                return [f"node --check failed for {rel}:\n{_text(res)}"]
            return []
        if ext == ".json":
            return _parse_problem(path, rel, lambda s: json.loads(s))
        if ext == ".toml":
            return _parse_problem(path, rel, tomllib.loads)
        if ext == ".go":
            res = self._run(["gofmt", "-e", "-l", rel])
            return [f"gofmt found a syntax error in {rel}:\n{_text(res)}"] if _failed(res) else []
        if ext in SIMPLE_CHECKS:
            res = self._run([*SIMPLE_CHECKS[ext], rel])
            return [f"{SIMPLE_CHECKS[ext][0]} check failed for {rel}:\n{_text(res)}"] if _failed(res) else []
        return []

    def _check_eslint(self, files: list[str]) -> list[str]:
        """Lint touched JS/TS files with the project's own ESLint, if it has one configured."""
        root = self._ws.root
        if not files:
            return []
        local = root / "node_modules" / ".bin" / ("eslint.cmd" if sys.platform == "win32" else "eslint")
        if not local.is_file() or not any((root / c).is_file() for c in ESLINT_CONFIGS):
            return []
        res = self._run([str(local), *files], BUILD_TIMEOUT)
        if res.returncode == 1:  # 1 = lint errors; 2 = ESLint itself failed, which is not the agent's fault
            return [f"eslint found problems:\n{_text(res)}"]
        return []

    def _check_python_lint(self, files: list[str]) -> list[str]:
        if not files:
            return []
        res = self._run(
            [sys.executable, "-m", "ruff", "check", "--no-cache", "--output-format=concise", *files]
        )
        if _failed(res) and "No module named" not in res.stderr:
            return [f"ruff check found problems:\n{_text(res)}"]
        return []

    # ----- project-level checks -----------------------------------------

    def _check_projects(self, files: list[str]) -> list[str]:
        root = self._ws.root
        exts = {Path(f).suffix.lower() for f in files}
        problems: list[str] = []
        if ".go" in exts and (root / "go.mod").is_file():
            res = self._run(["go", "build", "./..."], BUILD_TIMEOUT)
            if _failed(res):
                problems.append(f"go build failed:\n{_text(res)}")
            else:  # it compiles; vet catches the mistakes the compiler allows
                vet = self._run(["go", "vet", "./..."], BUILD_TIMEOUT)
                if _failed(vet):
                    problems.append(f"go vet found problems:\n{_text(vet)}")
        if ".rs" in exts and (root / "Cargo.toml").is_file():
            res = self._run(["cargo", "check", "--quiet", "--message-format", "short"], BUILD_TIMEOUT)
            if _failed(res):
                problems.append(f"cargo check failed:\n{_text(res)}")
        if exts & {".ts", ".tsx"} and (root / "tsconfig.json").is_file():
            tsc = _find_tsc(root)
            if tsc:
                res = self._run([tsc, "--noEmit", "--pretty", "false"], BUILD_TIMEOUT)
                if _failed(res):
                    problems.append(f"tsc --noEmit failed:\n{_text(res)}")
        return problems

    def _check_configured_command(self) -> list[str]:
        command = load_project_config(self._ws.root).get("verify_command")
        if not isinstance(command, str) or classify(command)[0] != "auto":
            return []  # missing, or not an auto-approved command: never run it unasked
        res = run_command(command, str(self._ws.root), BUILD_TIMEOUT, shell=True)
        if _failed(res):
            return [f"verify_command `{command}` failed:\n{_text(res)}"]
        return []

    def _run(self, argv: list[str], timeout: float = CHECK_TIMEOUT) -> CommandResult:
        return run_command(argv, str(self._ws.root), timeout)


def _failed(res: CommandResult) -> bool:
    """A real failure: not a missing tool (127) and not a timeout."""
    return res.returncode not in (0, 127, None) and not res.timed_out


def _text(res: CommandResult) -> str:
    return (res.output or "").strip()


def _python_syntax_problem(path: Path, rel: str) -> str | None:
    """Compile the file in this process: the same check as py_compile, without starting a Python
    process per file and without writing __pycache__ folders into the user's project."""
    try:
        if path.stat().st_size > MAX_PARSE_BYTES:
            return None
        source = path.read_bytes()
    except OSError:
        return None
    try:
        compile(source, rel, "exec", dont_inherit=True)
    except SyntaxError as exc:
        where = f'  File "{rel}", line {exc.lineno}'
        line = (exc.text or "").rstrip()
        pointer = f"\n    {line}\n    {' ' * max((exc.offset or 1) - 1, 0)}^" if line else ""
        return f"{where}{pointer}\n{type(exc).__name__}: {exc.msg}"
    except ValueError as exc:  # for example a null byte in the source
        return f"{rel}: {exc}"
    return None


def _parse_problem(path: Path, rel: str, parse) -> list[str]:  # type: ignore[no-untyped-def]
    try:
        if path.stat().st_size > MAX_PARSE_BYTES:
            return []
        parse(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:  # json and toml errors are ValueErrors
        return [f"{rel} is not valid: {exc}"]
    except OSError:
        return []
    return []


def _find_tsc(root: Path) -> str | None:
    local = root / "node_modules" / ".bin" / ("tsc.cmd" if sys.platform == "win32" else "tsc")
    if local.is_file():
        return str(local)
    return shutil.which("tsc")
