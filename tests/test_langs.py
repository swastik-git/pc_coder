import json
import shutil
import sys

import pytest

from pcoder.tools import langs
from pcoder.tools.langs import Check, describe, detect_profile, run_checks
from pcoder.tools.process import CommandResult
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.workspace import Workspace
from pcoder.verify import ProjectChecker

has_node = shutil.which("node") is not None


def make(tmp_path, files):
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return tmp_path


def names(checks):
    return [c.name for c in checks]


# ---------- detection ----------

def test_go_project_profile(tmp_path):
    p = detect_profile(make(tmp_path, {"go.mod": "module x\n"}))
    assert names(p.lint) == ["go vet", "gofmt"] and names(p.build) == ["go build"]
    assert p.lint[1].kind == "gofmt" and p.build[0].argv == ["go", "build", "./..."]


def test_node_profile_prefers_package_scripts_and_the_right_package_manager(tmp_path):
    scripts = {"lint": "eslint .", "typecheck": "tsc --noEmit", "build": "vite build",
               "format:check": "prettier --check ."}
    root = make(tmp_path, {"package.json": json.dumps({"scripts": scripts}), "yarn.lock": ""})
    p = detect_profile(root)
    assert names(p.lint) == ["yarn run lint", "yarn run typecheck", "yarn run format:check"]
    assert p.build[0].argv == ["yarn", "run", "build"]


def test_node_profile_falls_back_to_local_eslint_and_tsc(tmp_path):
    suffix = ".cmd" if sys.platform == "win32" else ""
    root = make(tmp_path, {"package.json": "{}", "eslint.config.js": "", "tsconfig.json": "{}",
                           f"node_modules/.bin/eslint{suffix}": "", f"node_modules/.bin/tsc{suffix}": ""})
    assert names(detect_profile(root).lint) == ["eslint", "tsc"]
    bare = make(tmp_path / "bare", {"package.json": "{}"})  # nothing configured: nothing detected
    assert detect_profile(bare).lint == []


def test_python_profile_follows_the_projects_own_config(tmp_path):
    ruff = detect_profile(make(tmp_path / "a", {"pyproject.toml": "[tool.ruff]\nline-length = 100\n"}))
    assert names(ruff.lint) == ["ruff"]
    flake = detect_profile(make(tmp_path / "b", {"setup.cfg": "[flake8]\nmax-line-length = 100\n"}))
    assert names(flake.lint) == ["flake8"]
    both = detect_profile(make(tmp_path / "c", {"pyproject.toml": "[tool.ruff]\n[tool.mypy]\nstrict = true\n"}))
    assert names(both.lint) == ["ruff", "mypy"]


def test_other_ecosystems(tmp_path):
    rust = detect_profile(make(tmp_path / "r", {"Cargo.toml": "[package]\n"}))
    assert names(rust.lint) == ["cargo clippy", "cargo fmt"] and names(rust.build) == ["cargo build"]
    assert names(detect_profile(make(tmp_path / "m", {"pom.xml": "<project/>"})).build) == ["mvn compile"]
    assert names(detect_profile(make(tmp_path / "g", {"build.gradle": ""})).build) == ["gradle build"]
    assert names(detect_profile(make(tmp_path / "n", {"App.csproj": "<Project/>"})).build) == ["dotnet build"]
    empty = detect_profile(tmp_path / "empty-does-not-exist")
    assert empty.lint == [] and empty.build == []


def test_describe_summarises_the_project(tmp_path):
    root = make(tmp_path, {"go.mod": "module x\n", "package.json": json.dumps({"scripts": {"test": "jest", "build": "x"}})})
    text = describe(root)
    assert "Go" in text and "go vet" in text and "package.json scripts: build, test" in text
    assert "test runners: go, npm" in text


# ---------- running (real tools where installed, fakes for the rest) ----------

def test_python_lint_really_runs_and_reports_findings(tmp_path):
    root = make(tmp_path, {"pyproject.toml": "[tool.ruff]\nline-length = 100\n",
                           "bad.py": "import os\n\nx = 1\n"})
    report = run_checks(root, detect_profile(root).lint)
    assert report.startswith("1 check(s) failed") and "FAIL ruff" in report and "F401" in report
    (root / "bad.py").write_text("x = 1\n", encoding="utf-8")
    assert run_checks(root, detect_profile(root).lint).startswith("all checks passed")
    assert run_checks(root, detect_profile(root).lint, target="bad.py").startswith("all checks passed")


@pytest.mark.skipif(not has_node, reason="node not installed")
def test_node_scripts_really_run(tmp_path):
    scripts = {"lint": 'node -e "process.exit(1)"', "build": 'node -e "console.log(`built`)"'}
    root = make(tmp_path, {"package.json": json.dumps({"scripts": scripts})})
    profile = detect_profile(root)
    assert "FAIL npm run lint" in run_checks(root, profile.lint)
    built = run_checks(root, profile.build)
    assert built.startswith("all checks passed") and "PASS npm run build" in built


def fake_runner(monkeypatch, results):
    calls = []

    def fake(argv, cwd, timeout, **kw):
        calls.append(list(argv))
        return results.get(argv[0], CommandResult(0, "", ""))

    monkeypatch.setattr(langs, "run_command", fake)
    return calls


def test_gofmt_failure_means_files_were_listed(monkeypatch, tmp_path):
    root = make(tmp_path, {"go.mod": "module x\n"})
    fake_runner(monkeypatch, {"gofmt": CommandResult(0, "main.go\nutil/u.go\n", "")})
    report = run_checks(root, detect_profile(root).lint)
    assert "FAIL gofmt" in report and "main.go" in report and "util/u.go" in report
    assert "PASS go vet" in report
    fake_runner(monkeypatch, {})
    assert run_checks(root, detect_profile(root).lint).startswith("all checks passed")


def test_go_vet_failure_shows_the_output(monkeypatch, tmp_path):
    root = make(tmp_path, {"go.mod": "module x\n"})
    fake_runner(monkeypatch, {"go": CommandResult(1, "", "main.go:9:2: Printf format %d has arg of type string")})
    report = run_checks(root, detect_profile(root).lint)
    assert "FAIL go vet" in report and "Printf format" in report


def test_missing_tools_are_skipped_and_timeouts_reported(monkeypatch, tmp_path):
    root = make(tmp_path, {"go.mod": "module x\n"})
    fake_runner(monkeypatch, {"go": CommandResult(127, "", "command not found: go"),
                              "gofmt": CommandResult(None, "", "", timed_out=True)})
    report = run_checks(root, detect_profile(root).lint)
    assert "SKIPPED go vet" in report and "TIMED OUT gofmt" in report
    assert report.startswith("1 check(s) failed")  # a timeout is a failure; a missing tool is not


def test_target_is_only_added_where_it_makes_sense(monkeypatch, tmp_path):
    root = make(tmp_path, {"go.mod": "module x\n"})
    calls = fake_runner(monkeypatch, {})
    run_checks(root, detect_profile(root).lint, target="pkg/a.go")
    assert ["gofmt", "-l", ".", "pkg/a.go"] in calls and ["go", "vet", "./..."] in calls


def test_nothing_detected_message():
    assert "nothing detected" in run_checks(None, [])  # type: ignore[arg-type]


# ---------- the tools ----------

def test_lint_build_and_info_tools(tmp_path):
    root = make(tmp_path, {"go.mod": "module x\n"})
    tools = {t.name: t for t in build_tools(Workspace(root), lambda c, t, r: None)}
    assert {"run_lint", "run_build", "project_info"} <= set(tools)
    assert "gofmt" in tools["project_info"].handler({})
    assert "project_info" in READ_ONLY_TOOLS
    assert "run_lint" not in READ_ONLY_TOOLS and "run_build" not in READ_ONLY_TOOLS  # they run code


# ---------- checks before "done" for JS and Go ----------

def test_before_done_runs_eslint_and_go_vet(monkeypatch, tmp_path):
    suffix = ".cmd" if sys.platform == "win32" else ""
    root = make(tmp_path, {"eslint.config.js": "", "go.mod": "module x\n",
                           f"node_modules/.bin/eslint{suffix}": ""})
    ws = Workspace(root)
    calls = []

    def fake(argv, cwd, timeout, **kw):
        calls.append(list(argv))
        if "eslint" in argv[0]:
            return CommandResult(1, "src/a.ts: 3:1 error no-unused-vars", "")
        if argv[:2] == ["go", "vet"]:
            return CommandResult(1, "", "main.go:5: unreachable code")
        return CommandResult(0, "", "")

    monkeypatch.setattr("pcoder.verify.run_command", fake)
    checker = ProjectChecker(ws)
    checker.turn_start()
    ws.write_text("src/a.ts", "const a = 1;\n")
    ws.write_text("main.go", "package main\n")
    report = checker.check()
    assert "eslint found problems" in report and "no-unused-vars" in report
    assert "go vet found problems" in report and "unreachable code" in report
    assert any(c[:2] == ["go", "build"] for c in calls)


def test_eslint_exit_code_2_is_not_blamed_on_the_agent(monkeypatch, tmp_path):
    suffix = ".cmd" if sys.platform == "win32" else ""
    root = make(tmp_path, {"eslint.config.js": "", f"node_modules/.bin/eslint{suffix}": ""})
    ws = Workspace(root)
    monkeypatch.setattr("pcoder.verify.run_command",
                        lambda argv, *a, **k: CommandResult(2, "", "config error") if "eslint" in argv[0]
                        else CommandResult(0, "", ""))
    checker = ProjectChecker(ws)
    checker.turn_start()
    ws.write_text("a.js", "const a = 1;\n")
    assert checker.check() is None


def test_check_dataclass_defaults():
    c = Check("x", ["x"])
    assert c.kind == "run" and not c.target_ok
