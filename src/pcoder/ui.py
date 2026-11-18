"""Terminal UI: colored streaming output, tool-call lines, approval prompt, status panel."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ARG_PREVIEW = 70


class Ui:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(highlight=False)
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tool_calls = 0
        self._mid_line = False  # True while streamed tokens leave the cursor mid-line

    # ----- screens -------------------------------------------------------

    def header(self, model: str, root: Path) -> None:
        body = Text.assemble(
            ("pcoder", "bold cyan"), ("  ", ""), (model, "bold"), "\n", (str(root), "dim")
        )
        self.console.print(Panel(body, border_style="cyan", padding=(0, 1)))
        self.console.print("[dim]Type a request. /help for commands, /exit to quit.[/dim]")

    def help(self) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2))
        rows = [
            ("/help", "show this list"),
            ("/status", "model, context use and token totals"),
            ("/budget", "show session token use against the budget"),
            ("/budget reset", "clear the token counter to continue after the limit"),
            ("/plan", "plan mode on or off: investigate and propose before any change"),
            ("/plan <request>", "plan this request, then approve it to run"),
            ("/reset", "start a new conversation (the old one stays saved)"),
            ("/sessions", "list saved conversations for this folder"),
            ("/resume [n]", "open a saved conversation (newest by default)"),
            ("/jobs", "list background jobs (/jobs stop <id> stops one)"),
            ("/mcp", "show connected MCP servers"),
            ("/log", "show the end of the diagnostic log"),
            ("/exit", "quit"),
            ("Ctrl+C", "stop the current request"),
        ]
        for cmd, desc in rows:
            table.add_row(f"[bold]{cmd}[/bold]", desc)
        self.console.print(table)

    def status(self, model: str, root: Path, used: int, limit: int | None, messages: int) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_row("model", model)
        table.add_row("folder", str(root))
        if limit:
            pct = min(100, round(100 * used / limit))
            table.add_row("context", f"~{used:,} / {limit:,} tokens ({pct}%)")
        table.add_row("messages", str(messages))
        table.add_row("tokens sent", f"{self.prompt_tokens:,}")
        table.add_row("tokens generated", f"{self.completion_tokens:,}")
        table.add_row("tool calls", str(self.tool_calls))
        self.console.print(Panel(table, title="status", border_style="cyan"))

    # ----- streaming events ---------------------------------------------

    def handle(self, ev: Mapping[str, Any]) -> None:
        kind = ev["type"]
        if kind == "token":
            self.console.print(ev["text"], end="", soft_wrap=True, markup=False, highlight=False)
            self._mid_line = not ev["text"].endswith("\n")
        elif kind == "tool_start":
            self._end_line()
            self.tool_calls += 1
            self.console.print(self._tool_line(ev["name"], ev["args"]))
        elif kind == "tool_end":
            if ev["ok"]:
                self.console.print("  [green]ok[/green]")
            else:
                self.console.print("  [red]failed[/red]")
        elif kind == "retry":
            self._end_line()
            self.console.print(f"[yellow]retrying ({ev['attempt']}): {ev['reason']}[/yellow]")
        elif kind == "recovery":
            self._end_line()
            self.console.print(f"[dim]{ev['reason']}[/dim]")
        elif kind == "plan_ready":
            self._end_line()
            self.console.print(Panel(Text(ev["plan"]), title="proposed plan", border_style="cyan"))
        elif kind == "usage":
            self.prompt_tokens += ev["prompt_tokens"]
            self.completion_tokens += ev["completion_tokens"]
        elif kind == "error":
            self._end_line()
            self.console.print(f"[bold red]error:[/bold red] {ev['message']}")
        elif kind == "done":
            self._end_line()
            if ev["stop_reason"] not in ("end_turn", "plan_ready"):
                self.console.print(
                    f"[yellow]stopped: {ev['stop_reason']} after {ev['steps']} steps[/yellow]"
                )

    def _end_line(self) -> None:
        if self._mid_line:
            self.console.print()
            self._mid_line = False

    @staticmethod
    def _tool_line(name: str, args: dict[str, Any]) -> Text:
        parts = []
        for key, value in args.items():
            shown = str(value).replace("\n", "\\n")
            if len(shown) > ARG_PREVIEW:
                shown = shown[:ARG_PREVIEW] + "..."
            parts.append(f"{key}={shown}")
        line = Text("> ", style="cyan")
        line.append(name, style="bold cyan")
        if parts:
            line.append("  " + "  ".join(parts), style="dim")
        return line

    # ----- approval ------------------------------------------------------

    async def ask_user(self, question: str, options: list[str]) -> str:
        self._end_line()
        self.console.print(Panel(Text(question), title="question", border_style="magenta",
                                 padding=(0, 1)))
        for i, option in enumerate(options, 1):
            self.console.print(f"  [bold]{i}[/bold]. {option}")
        answer = (await asyncio.to_thread(input, "  your answer: ")).strip()
        if answer.isdigit() and options and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        return answer

    async def ask_plan_approval(self) -> bool:
        answer = await asyncio.to_thread(input, "  approve this plan and run it? [y/N] ")
        return answer.strip().lower() in ("y", "yes")

    async def ask_shell_approval(self, command: str, tier: str, reason: str) -> bool:
        self._end_line()
        if tier == "danger":
            title, style = f"DANGER: {reason}. run this command?", "red"
        else:
            title, style = "run shell command?", "yellow"
        self.console.print(Panel(Text(command), title=title, border_style=style, padding=(0, 1)))
        answer = await asyncio.to_thread(input, "  allow? [y/N] ")
        return answer.strip().lower() in ("y", "yes")
