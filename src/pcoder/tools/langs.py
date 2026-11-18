"""Per-language lint and build commands, detected from the project's own files.

Python  ruff / flake8 / mypy (when configured), JavaScript and TypeScript  the package.json
scripts, ESLint, tsc, Go  go vet, gofmt, golangci-lint, go build, Rust  clippy, fmt, build,
plus Maven, Gradle and .NET builds.
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pcoder.tools.process import run_command
from pcoder.tools.testing import _node_manager
from pcoder.tools.workspace import cap_output

CHECK_TIMEOUT = 300
ESLINT_CONFIGS = ("eslint.config.js", "eslint.config.mjs", "eslint.config.cjs", "eslint.config.ts",
                  ".eslintrc", ".eslintrc.js", ".eslintrc.cjs", ".eslintrc.json", ".eslintrc.yml",
                  ".eslintrc.yaml")


@dataclass
class Check:
    name: str
    argv: list[str]
    kind: str = "run"  # "run": fail on a non-zero exit; "gofmt": fail if any file is listed
    target_ok: bool = False  # the optional target path may be appended


@dataclass
class Profile:
    lint: list[Check] = field(default_factory=list)
    build: list[Check] = field(default_factory=list)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _scripts(root: Path) -> dict[str, str]:
    try:
        data = json.loads(_read(root / "package.json"))
    except ValueError:
        return {}
    scripts = data.get("scripts") if isinstance(data, dict) else None
    return scripts if isinstance(scripts, dict) else {}


def _local_bin(root: Path, name: str) -> str | None:
    suffix = ".cmd" if sys.platform == "win32" else ""
    path = root / "node_modules" / ".bin" / f"{name}{suffix}"
    return str(path) if path.is_file() else None


def _python_ruff_available() -> bool:
    return shutil.which("ruff") is not None or run_command(
        [sys.executable, "-m", "ruff", "--version"], ".", 20).returncode == 0


def _python(root: Path, profile: Profile) -> None:
    pyproject = _read(root / "pyproject.toml")
    has_python = pyproject or any((root / n).is_file() for n in ("setup.py", "setup.cfg", "requirements.txt"))
    if not has_python and not any(root.glob("*.py")):
        return
    ruff_configured = "[tool.ruff" in pyproject or (root / "ruff.toml").is_file() or (root / ".ruff.toml").is_file()
    flake8_configured = (root / ".flake8").is_file() or "[flake8]" in _read(root / "setup.cfg") \
        or "[flake8]" in _read(root / "tox.ini")
    if flake8_configured and not ruff_configured:
        profile.lint.append(Check("flake8", [sys.executable, "-m", "flake8"], target_ok=True))
    elif ruff_configured or _python_ruff_available():
        exe = ["ruff"] if shutil.which("ruff") else [sys.executable, "-m", "ruff"]
        profile.lint.append(Check("ruff", [*exe, "check", "--no-cache", "."], target_ok=True))
    if "[tool.mypy" in pyproject or (root / "mypy.ini").is_file():
        profile.lint.append(Check("mypy", [sys.executable, "-m", "mypy", "."]))


def _node(root: Path, profile: Profile) -> None:
    if not (root / "package.json").is_file():
        return
    scripts = _scripts(root)
    pm = _node_manager(root)
    ran_lint = False
    for script in ("lint", "lint:check"):
        if script in scripts:
            profile.lint.append(Check(f"{pm} run {script}", [pm, "run", script]))
            ran_lint = True
            break
    eslint = _local_bin(root, "eslint")
    if not ran_lint and eslint and any((root / c).is_file() for c in ESLINT_CONFIGS):
        profile.lint.append(Check("eslint", [eslint, "."], target_ok=True))
    for script in ("typecheck", "type-check", "tsc"):
        if script in scripts:
            profile.lint.append(Check(f"{pm} run {script}", [pm, "run", script]))
            break
    else:
        tsc = _local_bin(root, "tsc")
        if tsc and (root / "tsconfig.json").is_file():
            profile.lint.append(Check("tsc", [tsc, "--noEmit", "--pretty", "false"]))
    for script in ("format:check", "prettier:check", "check-format"):
        if script in scripts:
            profile.lint.append(Check(f"{pm} run {script}", [pm, "run", script]))
            break
    if "build" in scripts:
        profile.build.append(Check(f"{pm} run build", [pm, "run", "build"]))


def _go(root: Path, profile: Profile) -> None:
    if not (root / "go.mod").is_file():
        return
    profile.lint.append(Check("go vet", ["go", "vet", "./..."]))
    profile.lint.append(Check("gofmt", ["gofmt", "-l", "."], kind="gofmt", target_ok=True))
    if any((root / n).is_file() for n in (".golangci.yml", ".golangci.yaml", ".golangci.toml")) \
            and shutil.which("golangci-lint"):
        profile.lint.append(Check("golangci-lint", ["golangci-lint", "run"]))
    profile.build.append(Check("go build", ["go", "build", "./..."]))


def _rust(root: Path, profile: Profile) -> None:
    if (root / "Cargo.toml").is_file():
        profile.lint.append(Check("cargo clippy", ["cargo", "clippy", "--quiet"]))
        profile.lint.append(Check("cargo fmt", ["cargo", "fmt", "--check"]))
        profile.build.append(Check("cargo build", ["cargo", "build", "--quiet"]))


def _jvm_dotnet(root: Path, profile: Profile) -> None:
    if (root / "pom.xml").is_file():
        profile.build.append(Check("mvn compile", ["mvn", "-q", "-DskipTests", "compile"]))
    elif any((root / n).is_file() for n in ("build.gradle", "build.gradle.kts")):
        wrapper = "gradlew.bat" if sys.platform == "win32" else "./gradlew"
        tool = wrapper if (root / Path(wrapper).name).is_file() else "gradle"
        profile.build.append(Check("gradle build", [tool, "build", "-x", "test"]))
    if any(root.glob("*.sln")) or any(root.glob("*.csproj")):
        profile.build.append(Check("dotnet build", ["dotnet", "build", "-nologo", "-v", "q"]))


def detect_profile(root: Path) -> Profile:
    profile = Profile()
    for detector in (_python, _node, _go, _rust, _jvm_dotnet):
        detector(root, profile)
    return profile


def run_checks(root: Path, checks: list[Check], target: str | None = None) -> str:
    """Run each check and report PASS or FAIL with the useful part of its output."""
    if not checks:
        return "nothing detected to run for this project"
    parts: list[str] = []
    failed = 0
    for check in checks:
        argv = [*check.argv, target] if target and check.target_ok else check.argv
        res = run_command(argv, str(root), CHECK_TIMEOUT)
        shown = " ".join(argv)[:140]
        if res.cancelled:
            parts.append(f"CANCELLED {check.name}")
            break
        if res.returncode == 127:
            parts.append(f"SKIPPED {check.name}: {res.stderr.strip()}")
            continue
        if res.timed_out:
            failed += 1
            parts.append(f"TIMED OUT {check.name} after {CHECK_TIMEOUT}s")
            continue
        listed = res.stdout.strip()
        bad = (check.kind == "gofmt" and bool(listed)) or (check.kind == "run" and res.returncode != 0)
        if bad:
            failed += 1
            body = ("these files need gofmt:\n" + listed) if check.kind == "gofmt" else res.output.strip()
            parts.append(f"FAIL {check.name}  ({shown})\n{cap_output(body, 3000)}")
        else:
            parts.append(f"PASS {check.name}")
    verdict = "all checks passed" if not failed else f"{failed} check(s) failed"
    return verdict + "\n" + "\n".join(parts)


def describe(root: Path) -> str:
    """What this project can do: stacks, test runners, lint and build commands, npm scripts."""
    from pcoder.projectinfo import detect_stacks
    from pcoder.tools.testing import detect_runners

    profile = detect_profile(root)
    lines = ["stacks: " + (", ".join(detect_stacks(root)) or "none recognised"),
             "test runners: " + (", ".join(detect_runners(root)) or "none detected"),
             "lint/typecheck: " + (", ".join(c.name for c in profile.lint) or "none detected"),
             "build: " + (", ".join(c.name for c in profile.build) or "none detected")]
    scripts = _scripts(root)
    if scripts:
        lines.append("package.json scripts: " + ", ".join(f"{k}" for k in sorted(scripts)[:20]))
    return "\n".join(lines)
