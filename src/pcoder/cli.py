"""Entry point: full-screen app by default, a plain line-based mode, or one request with -p."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from pcoder import __version__
from pcoder.agent.loop import APPROVED_TEXT
from pcoder.config import ConfigError, LLMConfig, default_env_files, load_config
from pcoder.jobs import JobError
from pcoder.ledger import Ledger
from pcoder.logs import setup_logging, tail
from pcoder.projectinfo import detect_stacks
from pcoder.prompt import SYSTEM_PROMPT, build_system_prompt
from pcoder.provider.catalog import get_model_info
from pcoder.session import ActiveSession, SessionInfo
from pcoder.ui import Ui
from pcoder.wiring import Runtime, build_runtime

__all__ = ["SYSTEM_PROMPT", "build_system_prompt", "main"]


def format_sessions(sessions: list[SessionInfo], current_id: str) -> str:
    if not sessions:
        return "no saved conversations for this folder"
    lines = []
    for i, s in enumerate(sessions, 1):
        mark = "*" if s.id == current_id else " "
        lines.append(f"{mark}{i:>3}  {s.updated.replace('T', ' ')}  {s.message_count:>4} msgs  {s.title}")
    return "\n".join(lines) + "\n(/resume <number> opens one; * is the current conversation)"


def pick_session(sessions: list[SessionInfo], arg: str) -> str | None:
    """Turn '/resume 3' (or an id) into a session id; empty means the newest."""
    if not arg:
        return sessions[0].id if sessions else None
    if arg.isdigit() and 1 <= int(arg) <= len(sessions):
        return sessions[int(arg) - 1].id
    return next((s.id for s in sessions if s.id.startswith(arg)), None)


async def _turn(rt: Runtime, ui: Ui, text: str) -> None:
    try:
        async for ev in rt.loop.run(text):
            ui.handle(ev)
    finally:
        # Save even if the turn was interrupted, so the work so far is not lost.
        rt.save()


async def _review_plan_plain(rt: Runtime, ui: Ui) -> None:
    if await ui.ask_plan_approval():
        rt.loop.approve_plan()
        await _turn(rt, ui, APPROVED_TEXT)
    else:
        rt.loop.reject_plan()
        ui.console.print("[dim]plan not approved. Still in plan mode: say what to change, "
                         "or type /plan to leave plan mode[/dim]")


async def _plain_main(rt: Runtime, ui: Ui, prompt: str | None) -> int:
    """Plain interface: connect MCP servers, run one request or the REPL, then shut down."""
    try:
        for line in await rt.start_mcp():
            ui.console.print(f"[dim]{line}[/dim]")
        if prompt:
            await _turn(rt, ui, prompt)
            ui.console.print(
                f"[dim]tokens sent {ui.prompt_tokens:,} · generated {ui.completion_tokens:,}"
                f" · tool calls {ui.tool_calls}[/dim]"
            )
            return 0
        return await _repl(rt, ui)
    finally:
        await rt.stop_mcp()


async def _repl(rt: Runtime, ui: Ui) -> int:
    cfg, loop = rt.cfg, rt.loop
    info = get_model_info(cfg.model)
    label = info.display_name if info else cfg.model
    ui.header(label, rt.root)
    job_news = rt.jobs.subscribe()
    while True:
        for note in job_news():
            ui.console.print(f"[dim]{note}[/dim]")
        try:
            line = (await asyncio.to_thread(input, "\npcoder> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return 0
        if line == "/help":
            ui.help()
            continue
        if line == "/status":
            ui.status(label, rt.root, loop.estimate_tokens(), cfg.context_limit, len(loop.messages))
            continue
        if line == "/reset":
            rt.new_conversation()
            ui.console.print("[dim]started a new conversation (the old one stays saved)[/dim]")
            continue
        if line == "/jobs" or line.startswith("/jobs "):
            arg = line[5:].strip()
            if arg.startswith("stop "):
                target = arg[5:].strip()
                try:
                    if rt.agents is not None and target in {r.id for r in rt.agents.list()}:
                        ui.console.print(f"[dim]{rt.agents.stop(target)}[/dim]")
                    else:
                        ui.console.print(f"[dim]{rt.jobs.stop(target)}[/dim]")
                except JobError as exc:
                    ui.console.print(f"[dim]{exc}[/dim]")
            else:
                ui.console.print(rt.jobs.describe())
                if rt.agents is not None and rt.agents.list():
                    ui.console.print(rt.agents.describe())
            continue
        if line == "/log":
            ui.console.print(tail())
            continue
        if line == "/mcp":
            ui.console.print("\n".join(rt.mcp.status_lines()) if rt.mcp else "no MCP servers configured")
            continue
        if line == "/sessions":
            ui.console.print(format_sessions(rt.session.store.list_sessions(rt.root), rt.session.id))
            continue
        if line == "/resume" or line.startswith("/resume "):
            chosen = pick_session(rt.session.store.list_sessions(rt.root), line[7:].strip())
            if chosen and rt.resume(chosen):
                ui.console.print(f"[dim]resumed a conversation with {len(loop.messages)} messages[/dim]")
            else:
                ui.console.print("[dim]no such saved conversation (try /sessions)[/dim]")
            continue
        if line == "/budget":
            ledger = Ledger()
            ui.console.print(
                f"[dim]session tokens {loop.total_tokens():,} of {cfg.session_token_budget:,}"
                f" (/budget reset clears this counter)\n"
                f"today {ledger.spent_today():,} of {cfg.daily_token_budget:,}"
                f" (${ledger.dollars_today():.4f})"
                f" · this month {ledger.spent_this_month():,}"
                f" (${ledger.dollars_this_month():.4f})[/dim]"
            )
            ledger.close()
            continue
        if line == "/budget reset":
            loop.reset_budget()
            rt.save()
            ui.console.print("[dim]token counter reset[/dim]")
            continue
        if line == "/plan" or line.startswith("/plan "):
            request = line[5:].strip()
            if not request:  # plain /plan switches plan mode on or off
                if loop.mode == "plan":
                    loop.leave_plan_mode()
                    ui.console.print("[dim]plan mode off: changes are allowed again[/dim]")
                else:
                    loop.enter_plan_mode()
                    ui.console.print("[dim]plan mode on: I will investigate and propose a plan "
                                     "before changing anything[/dim]")
                continue
            loop.enter_plan_mode()
            line = request
        try:
            await _turn(rt, ui, line)
            if loop.pending_plan:
                await _review_plan_plain(rt, ui)
        except KeyboardInterrupt:
            ui._end_line()
            ui.console.print("[yellow]interrupted[/yellow]")


def _run_fullscreen(cfg: LLMConfig, root: Path, resume: bool) -> int:
    from pcoder.ui_tui import PcoderApp, run_tui

    info = get_model_info(cfg.model)
    session = ActiveSession(root)
    holder: dict[str, Runtime] = {}

    def make_loop(approve, ask):  # type: ignore[no-untyped-def]
        holder["rt"] = build_runtime(cfg, root, approve, ask, session)
        return holder["rt"].loop

    app = PcoderApp(
        make_loop,
        model_label=info.display_name if info else cfg.model,
        root=root,
        session_budget=cfg.session_token_budget,
        daily_budget=cfg.daily_token_budget,
        ledger=Ledger(),
        session=session,
        resume_latest=resume,
        show_shell_logs=cfg.show_shell_logs,
    )
    rt = holder["rt"]
    app.closers.append(rt.close)
    app.set_jobs(rt.jobs, rt.agents)
    if rt.lsp is not None:
        app.lsp_status = rt.lsp.status
    if rt.mcp is not None:  # servers connect in the background after the screen is up
        app.runtime_start = rt.start_mcp
        app.async_closers.append(rt.stop_mcp)
        app.mcp_status = rt.mcp.status_lines
    return run_tui(app)


def _run_evals(cfg: LLMConfig, names: list[str]) -> int:
    from pcoder.evals import format_results, run_evals, save_results

    try:
        results = asyncio.run(run_evals(cfg, names))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print("\n" + format_results(results))
    print(f"saved: {save_results(results, cfg.model)}")
    ran = [r for r in results if r.status != "skipped"]
    return 0 if ran and all(r.status == "pass" for r in ran) else 1


def run_doctor(root: Path) -> int:
    """Print what pcoder can see: settings files, model, and which tools are installed."""
    import shutil

    print(f"pcoder {__version__} on Python {sys.version.split()[0]} ({sys.platform})")
    print(f"project folder: {root}")
    files = default_env_files(root)
    print("settings files found: " + (", ".join(files) if files else "none"))
    code = 0
    try:
        cfg = load_config(env_file=files)
        print(f"model: {cfg.model}  via {cfg.base_url}")
        if cfg.api_key.endswith("...") or cfg.api_key.lower() in ("sk-or-...", "your-key-here"):
            print("API key: still the placeholder from .env.example - put your real key in .env")
            code = 2
        else:
            print(f"API key: set ({len(cfg.api_key)} characters, not shown)")
        print(f"limits: context {cfg.context_limit:,} · session {cfg.session_token_budget:,} · "
              f"daily {cfg.daily_token_budget:,} tokens")
    except ConfigError as exc:
        print(f"settings problem: {exc}")
        print("fix: copy .env.example to .env (in the project, ~/.pcoder, or the pcoder folder)")
        code = 2
    print(f"log file: {setup_logging()}")
    print("stacks detected: " + (", ".join(detect_stacks(root)) or "none"))
    print("tools on PATH:")
    for tool in ("git", "rg", "node", "npm", "go", "gofmt", "cargo", "dotnet", "java", "mvn",
                 "ruby", "php"):
        print(f"  {tool:7} {shutil.which(tool) or '-'}")
    print("(missing tools only limit the checks and test runners for that language)")
    from pcoder.lsp import LspManager

    print("language servers (type-aware lookups, rename, diagnostics):")
    print(LspManager(root).status())
    if code == 0:
        embed = "off" if cfg.embed_backend == "off" else (
            f"{cfg.embed_backend}: {cfg.embed_model or 'default model'}")
        print(f"semantic search embeddings: {embed}")
        print(f"image analysis model: {cfg.vision_model}")
        print(f"skills folder: {cfg.skills_dir or '~/.pcoder/skills (default)'}")
        print(f"shell output blocks in the app: {'shown' if cfg.show_shell_logs else 'hidden'} "
              "(PCODER_SHOW_SHELL_LOGS)")
    try:
        import pypdf  # noqa: F401
        print("documents: PDF, Word, PowerPoint, Excel readable")
    except ImportError:
        print("documents: pypdf missing, PDFs unreadable (pip install pypdf)")
    return code


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Windows consoles default to cp1252 and crash on model output such as arrows or emoji.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(prog="pcoder", description="Personal coding agent")
    parser.add_argument("-p", "--prompt", help="run one request and exit")
    parser.add_argument("--cwd", default=".", help="project directory (default: current)")
    parser.add_argument("--resume", action="store_true", help="continue the last saved conversation")
    parser.add_argument("--plain", action="store_true",
                        help="use the simple line-based interface instead of the full-screen one")
    parser.add_argument("--doctor", action="store_true",
                        help="check the setup (settings, tools on PATH) and exit")
    parser.add_argument("--eval", nargs="*", metavar="TASK",
                        help="run evaluation tasks (all if none named) with the real model, then exit")
    parser.add_argument("--eval-list", action="store_true", help="list the evaluation tasks and exit")
    parser.add_argument("-V", "--version", action="version", version=f"pcoder {__version__}")
    args = parser.parse_args(argv)

    if args.eval_list:
        from pcoder.evals import list_tasks

        print(list_tasks())
        return 0
    root = Path(args.cwd).resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    if args.doctor:
        return run_doctor(root)
    try:
        cfg = load_config(env_file=default_env_files(root))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        print("run `pcoder --doctor` to see where settings are looked for", file=sys.stderr)
        return 2

    setup_logging()
    from pcoder.retention import cleanup

    cleanup()  # at most once a day: drops conversations and indexes nobody has used for months
    if args.eval is not None:
        return _run_evals(cfg, args.eval)
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if not args.prompt and not args.plain and interactive:
        return _run_fullscreen(cfg, root, resume=args.resume)

    ui = Ui()
    rt = build_runtime(cfg, root, ui.ask_shell_approval, ui.ask_user,
                       background=args.prompt is None)  # a one-shot run ends before helpers report
    try:
        if args.resume and not rt.resume():
            ui.console.print("[dim]no saved conversation for this folder; starting fresh[/dim]")
        return asyncio.run(_plain_main(rt, ui, args.prompt))
    except KeyboardInterrupt:
        print()
        return 130
    finally:
        rt.close()


if __name__ == "__main__":
    raise SystemExit(main())
