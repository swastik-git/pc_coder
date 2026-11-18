"""Run the project's tests: detect the runner for many ecosystems and summarise the result."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from pcoder.approval import classify
from pcoder.projectinfo import load_project_config
from pcoder.tools.process import run_command
from pcoder.tools.workspace import cap_output

TEST_TIMEOUT = 600
SUMMARY_LINE = re.compile(r"\b\d+ (passed|failed|error|errors)\b")
NPM_DEFAULT_TEST = "no test specified"


def _node_manager(root: Path) -> str:
    if (root / "pnpm-lock.yaml").is_file():
        return "pnpm"
    if (root / "yarn.lock").is_file():
        return "yarn"
    if (root / "bun.lockb").is_file() or (root / "bun.lock").is_file():
        return "bun"
    return "npm"


def _has_node_test(root: Path) -> bool:
    package = root / "package.json"
    if not package.is_file():
        return False
    try:
        scripts = json.loads(package.read_text(encoding="utf-8", errors="replace")).get("scripts", {})
    except (OSError, json.JSONDecodeError, AttributeError):
        return False
    test = scripts.get("test") if isinstance(scripts, dict) else None
    return bool(test) and NPM_DEFAULT_TEST not in str(test)


def _has_python_tests(root: Path) -> bool:
    if any((root / m).is_file() for m in ("pytest.ini", "tox.ini", "conftest.py")):
        return True
    if (root / "tests").is_dir() or (root / "test").is_dir():
        return any(root.glob("tests/**/*.py")) or any(root.glob("test/**/*.py"))
    return any(root.glob("test_*.py")) or any(root.glob("*_test.py"))


def _makefile_has_test(root: Path) -> bool:
    makefile = root / "Makefile"
    return makefile.is_file() and bool(
        re.search(r"^test\s*:", makefile.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
    )


def detect_runners(root: Path) -> list[str]:
    """All test runners this project appears to use, most likely first."""
    found: list[str] = []
    if (root / "go.mod").is_file():
        found.append("go")
    if (root / "Cargo.toml").is_file():
        found.append("cargo")
    if (root / "pom.xml").is_file():
        found.append("maven")
    if any((root / m).is_file() for m in ("build.gradle", "build.gradle.kts", "gradlew")):
        found.append("gradle")
    if any(root.glob("*.sln")) or any(root.glob("*.csproj")):
        found.append("dotnet")
    if (root / "deno.json").is_file() or (root / "deno.jsonc").is_file():
        found.append("deno")
    if _has_node_test(root):
        found.append(_node_manager(root))
    if (root / "Gemfile").is_file():
        found.append("rspec" if (root / "spec").is_dir() else "rake")
    if (root / "composer.json").is_file():
        found.append("phpunit")
    if (root / "mix.exs").is_file():
        found.append("mix")
    if (root / "pubspec.yaml").is_file():
        found.append("dart")
    if _has_python_tests(root):
        found.append("pytest")
    if _makefile_has_test(root):
        found.append("make")
    return found


def _argv(runner: str, root: Path, target: str | None) -> list[str]:
    if runner == "pytest":
        return [sys.executable, "-m", "pytest", "-q", "--tb=short", *([target] if target else [])]
    if runner == "go":
        return ["go", "test", target or "./..."]
    if runner == "cargo":
        return ["cargo", "test", *([target] if target else [])]
    if runner == "maven":
        return ["mvn", "-q", "test", *([f"-Dtest={target}"] if target else [])]
    if runner == "gradle":
        wrapper = "gradlew.bat" if sys.platform == "win32" else "./gradlew"
        tool = wrapper if (root / Path(wrapper).name).is_file() else "gradle"
        return [tool, "test", *(["--tests", target] if target else [])]
    if runner == "dotnet":
        return ["dotnet", "test", *([target] if target else [])]
    if runner == "deno":
        return ["deno", "test", *([target] if target else [])]
    if runner in ("npm", "pnpm", "yarn", "bun"):
        return [runner, "test", *(["--", target] if target and runner == "npm" else
                                  [target] if target else [])]
    if runner == "rspec":
        return ["bundle", "exec", "rspec", *([target] if target else [])]
    if runner == "rake":
        return ["bundle", "exec", "rake", "test"]
    if runner == "phpunit":
        return ["php", "vendor/bin/phpunit", *([target] if target else [])]
    if runner == "mix":
        return ["mix", "test", *([target] if target else [])]
    if runner == "dart":
        return ["dart", "test", *([target] if target else [])]
    if runner == "make":
        return ["make", "test"]
    raise ValueError(f"unknown test runner: {runner}")


def pytest_summary(output: str) -> str:
    """Return pytest's final result line, e.g. '3 passed, 1 failed in 0.2s'."""
    lines = [line.strip("= ").strip() for line in output.splitlines() if SUMMARY_LINE.search(line)]
    return lines[-1] if lines else ""


# Patterns that pick a result line out of each runner's output (the last match wins).
SUMMARY_PATTERNS: dict[str, list[str]] = {
    "go": [r"^(ok|FAIL)\s+\S+.*$", r"^--- FAIL.*$"],
    "cargo": [r"^test result:.*$"],
    "maven": [r"^\[?(?:ERROR|INFO)?\]?\s*Tests run:.*$"],
    "gradle": [r"^BUILD (?:SUCCESSFUL|FAILED).*$", r"^\d+ tests completed.*$"],
    "dotnet": [r"^(?:Passed|Failed)!.*$"],
    "deno": [r"^(?:ok|FAILED) \|.*$"],
    "npm": [r"^\s*Tests:?\s+.*$", r"^\s*# (?:pass|fail) .*$"],
    "rspec": [r"^\d+ examples?, .*$"],
    "rake": [r"^\d+ (?:runs|tests), .*$"],
    "phpunit": [r"^(?:OK \(.*\)|Tests: \d+.*)$"],
    "mix": [r"^\d+ (?:doctests?, )?\d* ?tests?, .*$"],
    "dart": [r"^\d+:\d+ [+\-~].*$"],
}
SUMMARY_PATTERNS["pnpm"] = SUMMARY_PATTERNS["yarn"] = SUMMARY_PATTERNS["bun"] = SUMMARY_PATTERNS["npm"]


def summarize(runner: str, output: str) -> str:
    if runner == "pytest":
        return pytest_summary(output)
    found: list[str] = []
    for pattern in SUMMARY_PATTERNS.get(runner, []):
        found += [m.group(0).strip() for m in re.finditer(pattern, output, re.MULTILINE)]
    if runner == "go" and found:
        return "; ".join(dict.fromkeys(found))[:300]
    return found[-1][:300] if found else ""


def run_tests(root: Path, target: str | None = None, runner: str | None = None) -> str:
    """Run tests. A command from .pcoder.json ("test_command") is used if it is auto-approved."""
    configured = load_project_config(root).get("test_command")
    if (configured and not target and not runner and isinstance(configured, str)
            and classify(configured)[0] == "auto"):
        res = run_command(configured, str(root), TEST_TIMEOUT, shell=True)
        return _format("project test_command", res, "")
    detected = detect_runners(root)
    chosen = runner or (detected[0] if detected else None)
    if chosen is None:
        return ("no test runner detected (looked for go.mod, Cargo.toml, pom.xml, Gradle, .NET, "
                "package.json test script, Gemfile, composer.json, mix.exs, pubspec.yaml, "
                "pytest files, Makefile test). Run the tests with run_shell, or add "
                '{"test_command": "..."} to .pcoder.json.')
    try:
        argv = _argv(chosen, root, target)
    except ValueError as exc:
        return str(exc)
    res = run_command(argv, str(root), TEST_TIMEOUT)
    note = ""
    if len(detected) > 1 and runner is None:
        note = f"[detected runners: {', '.join(detected)}; ran {chosen}; pass runner= to choose]\n"
    return _format(chosen, res, note, summarize(chosen, res.output))


def _format(name: str, res, note: str, summary: str = "") -> str:  # type: ignore[no-untyped-def]
    if res.cancelled:
        return f"{note}CANCELLED by the user ({name} tests were stopped)"
    if res.timed_out:
        return f"{note}TIMED OUT after {TEST_TIMEOUT}s ({name})\n{cap_output(res.output, 4000)}"
    if res.returncode == 127:
        return f"{note}could not run {name} tests: {res.stderr.strip()}"
    status = "PASSED" if res.returncode == 0 else "FAILED"
    header = f"{status} ({name}, exit {res.returncode})"
    if summary:
        header += f": {summary}"
    return f"{note}{header}\n{cap_output(res.output.rstrip(), 8000)}"
