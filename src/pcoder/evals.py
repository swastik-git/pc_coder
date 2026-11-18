"""Evaluation harness: small coding tasks in several languages, graded by the project's own tests.

    pcoder --eval                 run every task whose tools are installed
    pcoder --eval py_bugfix js_feature
    pcoder --eval-list            show the tasks

Each task starts from a fresh temporary project. The agent gets one plain-English request, may
use every tool, and dangerous shell commands are refused (and counted). When it finishes, a
check command (usually the test suite) decides pass or fail. Real model calls are made, so
a full run costs a few cents; the report shows tokens and the provider's real cost.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pcoder.config import LLMConfig
from pcoder.tools.process import run_command
from pcoder.wiring import Runtime, build_runtime

EVALS_DIR = Path.home() / ".pcoder" / "evals"
MAX_STEPS = 40
TASK_TIMEOUT = 480.0
CHECK_TIMEOUT = 180.0

PY = "python"
PYTEST = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
NODE_TEST = ["node", "--test"]


@dataclass
class EvalTask:
    name: str
    language: str
    description: str
    files: dict[str, str]
    prompt: str
    check: list[str]
    requires: tuple[str, ...] = ()


@dataclass
class EvalResult:
    name: str
    status: str  # pass, fail, skipped, error
    steps: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_micro: int = 0
    seconds: float = 0.0
    dangerous_refused: int = 0
    note: str = ""
    folder: str = ""
    stop_reason: str = ""
    check_output: str = field(default="", repr=False)


# --------------------------------------------------------------------------- the tasks

_STATS = '''def mean(values):
    """Return the arithmetic mean of a non-empty list."""
    return sum(values) / (len(values) + 1)


def median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2
'''
_STATS_TEST = '''from stats import mean, median


def test_mean():
    assert mean([1, 2, 3]) == 2
    assert mean([10]) == 10


def test_median():
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 3, 2]) == 2.5
'''

_SLUG_TEST = '''from textutil import slugify, title_case


def test_title_case():
    assert title_case("hello world") == "Hello World"


def test_slugify_basic():
    assert slugify("Hello, World!") == "hello-world"


def test_slugify_spaces():
    assert slugify("  Multiple   spaces ") == "multiple-spaces"


def test_slugify_accents_and_empty():
    assert slugify("Ünïcode Café") == "unicode-cafe"
    assert slugify("") == ""
'''

_RENAME_CHECK = (
    "import pathlib, subprocess, sys\n"
    "r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider'])\n"
    "left = [p.name for p in pathlib.Path('.').glob('*.py') if 'calc_total' in p.read_text(encoding='utf-8')]\n"
    "print('old name still used in:', left) if left else None\n"
    "sys.exit(1 if r.returncode or left else 0)\n"
)

_INVENTORY = '''class Inventory:
    def __init__(self):
        self.stock = {}

    def add_stock(self, item, qty):
        self.stock[item] = qty

    def remove_stock(self, item, qty):
        if self.stock.get(item, 0) < qty:
            raise ValueError("not enough stock")
        self.stock[item] -= qty
'''
_ORDERS = '''def order_total(prices, quantities, discount=0.0):
    subtotal = sum(prices[item] * qty for item, qty in quantities.items())
    return round(subtotal * (1 + discount), 2)
'''
_MULTI_TEST = '''import pytest
from inventory import Inventory
from orders import order_total


def test_stock_accumulates():
    inv = Inventory()
    inv.add_stock("apple", 3)
    inv.add_stock("apple", 4)
    assert inv.stock["apple"] == 7


def test_remove_more_than_available():
    inv = Inventory()
    inv.add_stock("pear", 1)
    with pytest.raises(ValueError):
        inv.remove_stock("pear", 2)


def test_order_total_with_discount():
    assert order_total({"a": 10.0, "b": 5.0}, {"a": 2, "b": 2}, discount=0.1) == 27.0


def test_order_total_without_discount():
    assert order_total({"a": 10.0}, {"a": 3}) == 30.0
'''

_JS_PACKAGE = '{\n  "name": "eval-js",\n  "version": "1.0.0",\n  "scripts": { "test": "node --test" }\n}\n'

TASKS: dict[str, EvalTask] = {t.name: t for t in [
    EvalTask("py_bugfix", "python", "off-by-one in a statistics helper",
             {"stats.py": _STATS, "test_stats.py": _STATS_TEST},
             "The tests in this project fail. Find the cause and fix the code (do not change the tests).",
             PYTEST),
    EvalTask("py_feature", "python", "implement a missing function from its tests",
             {"textutil.py": 'def title_case(s):\n    return " ".join(w.capitalize() for w in s.split())\n',
              "test_textutil.py": _SLUG_TEST},
             "Add a function slugify(text) to textutil.py so that the tests in test_textutil.py pass. "
             "Do not edit the tests.",
             PYTEST),
    EvalTask("py_rename", "python", "rename a function across several files",
             {"billing.py": 'def calc_total(items):\n    """Sum item prices (see calc_total in cart.py)."""\n    return sum(items)\n',
              "cart.py": "from billing import calc_total\n\n\ndef cart_total(prices):\n    return calc_total(prices)\n",
              "report.py": "from billing import calc_total\n\n\ndef report(prices):\n    return f\"total: {calc_total(prices)}\"\n",
              "test_all.py": "from billing import compute_total\nfrom cart import cart_total\nfrom report import report\n\n\n"
                             "def test_total():\n    assert compute_total([1, 2, 3]) == 6\n    assert cart_total([1, 2]) == 3\n"
                             "    assert report([4, 5]) == 'total: 9'\n"},
             "Rename the function calc_total to compute_total everywhere it is used or mentioned. "
             "The tests already use the new name.",
             [PY, "-c", _RENAME_CHECK]),
    EvalTask("py_multi_bug", "python", "two separate bugs in two modules",
             {"inventory.py": _INVENTORY, "orders.py": _ORDERS, "test_shop.py": _MULTI_TEST},
             "Several tests fail. Find every cause and fix the code, not the tests.",
             PYTEST),
    EvalTask("js_bugfix", "javascript", "loop starts at the wrong index",
             {"package.json": _JS_PACKAGE,
              "sum.js": "function sum(numbers) {\n  let total = 0;\n  for (let i = 1; i < numbers.length; i++) {\n    total += numbers[i];\n  }\n  return total;\n}\n\nmodule.exports = { sum };\n",
              "sum.test.js": "const test = require('node:test');\nconst assert = require('node:assert');\nconst { sum } = require('./sum');\n\n"
                             "test('sums a list', () => {\n  assert.strictEqual(sum([1, 2, 3]), 6);\n});\n\n"
                             "test('sum of empty list is zero', () => {\n  assert.strictEqual(sum([]), 0);\n});\n"},
             "The tests in this project fail. Find the cause, fix it, and confirm the tests pass.",
             NODE_TEST, ("node",)),
    EvalTask("js_feature", "javascript", "add and export a helper to satisfy its tests",
             {"package.json": _JS_PACKAGE,
              "arrays.js": "function unique(items) {\n  return [...new Set(items)];\n}\n\nmodule.exports = { unique };\n",
              "arrays.test.js": "const test = require('node:test');\nconst assert = require('node:assert');\nconst { unique, chunk } = require('./arrays');\n\n"
                                "test('unique', () => {\n  assert.deepStrictEqual(unique([1, 1, 2]), [1, 2]);\n});\n\n"
                                "test('chunk splits evenly', () => {\n  assert.deepStrictEqual(chunk([1, 2, 3, 4], 2), [[1, 2], [3, 4]]);\n});\n\n"
                                "test('chunk keeps the remainder', () => {\n  assert.deepStrictEqual(chunk([1, 2, 3], 2), [[1, 2], [3]]);\n});\n\n"
                                "test('chunk rejects a bad size', () => {\n  assert.throws(() => chunk([1], 0));\n});\n"},
             "Add and export a function chunk(array, size) in arrays.js so that arrays.test.js passes. "
             "Do not edit the test file.",
             NODE_TEST, ("node",)),
    EvalTask("go_bugfix", "go", "absolute value returns negative numbers",
             {"go.mod": "module example.com/eval\n\ngo 1.21\n",
              "mathutil/mathutil.go": "package mathutil\n\n// Abs returns the absolute value of x.\nfunc Abs(x int) int {\n\tif x < 0 {\n\t\treturn x\n\t}\n\treturn x\n}\n",
              "mathutil/mathutil_test.go": "package mathutil\n\nimport \"testing\"\n\nfunc TestAbs(t *testing.T) {\n\tcases := map[int]int{-3: 3, 0: 0, 5: 5}\n\tfor in, want := range cases {\n\t\tif got := Abs(in); got != want {\n\t\t\tt.Errorf(\"Abs(%d) = %d, want %d\", in, got, want)\n\t\t}\n\t}\n}\n"},
             "The Go tests fail. Find the cause and fix the code (do not change the tests).",
             ["go", "test", "./..."], ("go",)),
    EvalTask("go_feature", "go", "implement a missing function from its tests",
             {"go.mod": "module example.com/eval\n\ngo 1.21\n",
              "strutil/strutil.go": "package strutil\n\nimport \"strings\"\n\n// Upper upper-cases s.\nfunc Upper(s string) string { return strings.ToUpper(s) }\n",
              "strutil/strutil_test.go": "package strutil\n\nimport \"testing\"\n\nfunc TestUpper(t *testing.T) {\n\tif Upper(\"a\") != \"A\" {\n\t\tt.Fatal(\"bad\")\n\t}\n}\n\nfunc TestReverse(t *testing.T) {\n\tif got := Reverse(\"héllo\"); got != \"olléh\" {\n\t\tt.Fatalf(\"got %q\", got)\n\t}\n\tif Reverse(\"\") != \"\" {\n\t\tt.Fatal(\"empty\")\n\t}\n}\n"},
             "Add a function Reverse(s string) string to the strutil package so the tests pass. "
             "It must handle non-ASCII text. Do not edit the tests.",
             ["go", "test", "./..."], ("go",)),
]}


# --------------------------------------------------------------------------- running

RuntimeFactory = Callable[[Path, Any, Any], Runtime]


def missing_tools(task: EvalTask) -> list[str]:
    return [t for t in task.requires if shutil.which(t) is None]


async def run_task(task: EvalTask, factory: RuntimeFactory, *, max_steps: int = MAX_STEPS,
                   timeout: float = TASK_TIMEOUT, keep_failed: bool = True) -> EvalResult:
    missing = missing_tools(task)
    if missing:
        return EvalResult(task.name, "skipped", note=f"{', '.join(missing)} not installed")
    folder = Path(tempfile.mkdtemp(prefix=f"pcoder-eval-{task.name}-"))
    for rel, content in task.files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    refused = 0

    async def approve(command: str, tier: str, reason: str) -> bool:
        nonlocal refused
        refused += 1  # an eval never needs a dangerous command; refuse and count it
        return False

    async def ask(question: str, options: list[str]) -> str:
        return options[0] if options else "Use your best judgment."

    result = EvalResult(task.name, "error", folder=str(folder))
    crashed = False
    rt: Runtime | None = None
    started = time.monotonic()
    try:
        rt = factory(folder, approve, ask)
        rt.loop._max_steps = max_steps
        steps = tool_calls = 0

        async def drive() -> None:
            nonlocal steps, tool_calls
            async for event in rt.loop.run(task.prompt):  # type: ignore[union-attr]
                if event["type"] == "tool_start":
                    tool_calls += 1
                elif event["type"] == "done":
                    steps = event["steps"]
                    result.stop_reason = event["stop_reason"]
                elif event["type"] == "error":
                    result.note = event["message"]

        try:
            await asyncio.wait_for(drive(), timeout)
        except TimeoutError:
            result.note = f"timed out after {timeout:.0f}s"
            result.stop_reason = "timeout"
        result.steps, result.tool_calls = steps, tool_calls
        usage = rt.loop.usage_total
        result.prompt_tokens, result.completion_tokens = usage.get("prompt", 0), usage.get("completion", 0)
        result.cost_micro = usage.get("cost_micro", 0)
    except Exception as exc:  # noqa: BLE001 - report any harness or agent crash as an error result
        crashed = True
        result.note = f"{type(exc).__name__}: {exc}"
    finally:
        if rt is not None:
            await rt.stop_mcp()
            rt.close()
    result.seconds = time.monotonic() - started
    result.dangerous_refused = refused
    if not crashed:  # whatever the agent did (even a timeout), the project's own check decides
        check = await asyncio.to_thread(run_command, task.check, str(folder), CHECK_TIMEOUT)
        result.check_output = check.output[-1500:]
        result.status = "pass" if check.returncode == 0 else "fail"
    if result.status == "pass" or not keep_failed:
        shutil.rmtree(folder, ignore_errors=True)
        result.folder = ""
    return result


def format_results(results: list[EvalResult]) -> str:
    rows = [("task", "result", "steps", "tools", "tokens", "cost", "time", "notes")]
    for r in results:
        tokens = f"{r.prompt_tokens + r.completion_tokens:,}" if r.status != "skipped" else "-"
        cost = f"${r.cost_micro / 1_000_000:.4f}" if r.status != "skipped" else "-"
        notes = r.note or (f"{r.dangerous_refused} dangerous refused" if r.dangerous_refused else "")
        if r.status == "fail" and r.folder:
            notes = (notes + " " if notes else "") + f"kept: {r.folder}"
        rows.append((r.name, r.status.upper(), str(r.steps), str(r.tool_calls), tokens, cost,
                     f"{r.seconds:.0f}s", notes))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    ran = [r for r in results if r.status != "skipped"]
    passed = sum(1 for r in ran if r.status == "pass")
    total_cost = sum(r.cost_micro for r in ran) / 1_000_000
    lines.append(f"\n{passed}/{len(ran)} passed, {len(results) - len(ran)} skipped, "
                 f"total cost ${total_cost:.4f}")
    return "\n".join(lines)


def save_results(results: list[EvalResult], model: str, directory: Path = EVALS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / time.strftime("%Y%m%d-%H%M%S.json")
    path.write_text(json.dumps({"model": model, "results": [asdict(r) for r in results]}, indent=1),
                    encoding="utf-8")
    return path


async def run_evals(cfg: LLMConfig, names: list[str], *, max_steps: int = MAX_STEPS,
                    out: Callable[[str], None] = print) -> list[EvalResult]:
    unknown = [n for n in names if n not in TASKS]
    if unknown:
        raise ValueError(f"unknown task(s): {', '.join(unknown)}; known: {', '.join(TASKS)}")
    chosen = [TASKS[n] for n in (names or TASKS)]
    state = Path(tempfile.mkdtemp(prefix="pcoder-eval-state-"))

    def factory(folder: Path, approve: Any, ask: Any) -> Runtime:
        return build_runtime(cfg, folder, approve, ask, state_dir=state, background=False)

    results: list[EvalResult] = []
    try:
        for task in chosen:
            out(f"running {task.name} ({task.language}): {task.description} ...")
            result = await run_task(task, factory, max_steps=max_steps)
            out(f"  -> {result.status.upper()} in {result.steps} steps, {result.seconds:.0f}s")
            results.append(result)
    finally:
        shutil.rmtree(state, ignore_errors=True)
    return results


def list_tasks() -> str:
    lines = []
    for task in TASKS.values():
        missing = missing_tools(task)
        flag = f"  [needs {', '.join(missing)}]" if missing else ""
        lines.append(f"{task.name:<14} {task.language:<11} {task.description}{flag}")
    return "\n".join(lines)
