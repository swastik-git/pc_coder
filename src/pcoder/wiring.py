"""Builds a ready-to-run agent: tools, session, spend ledger, hooks. Interfaces use this."""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pcoder.agent.assemble import make_hint
from pcoder.agent.loop import ZERO_USAGE, AgentLoop
from pcoder.agent.streaming import LLMStreamer
from pcoder.agent.subagent import (
    BackgroundAgents,
    Researcher,
    make_background_tools,
    make_dispatch_tool,
)
from pcoder.codeintel.index import INDEX_DIR, CodeIndex
from pcoder.codeintel.semantic import SemanticSearch, build_embedder
from pcoder.config import LLMConfig
from pcoder.jobs import JOBS_DIR, JobManager
from pcoder.ledger import Ledger
from pcoder.lsp import LspManager
from pcoder.mcp_client import USER_CONFIG, McpManager, load_specs
from pcoder.prompt import build_system_prompt
from pcoder.provider.openai_compat import build_adapter
from pcoder.security import register_secret
from pcoder.session import SESSIONS_DIR, ActiveSession, todo_path
from pcoder.skills import SKILLS_DIR, list_skills
from pcoder.tokens import preload as preload_tokenizer
from pcoder.tools.registry import READ_ONLY_TOOLS, build_tools
from pcoder.tools.todo import TodoStore
from pcoder.tools.vision import ImageAnalyzer
from pcoder.tools.workspace import Workspace
from pcoder.verify import ProjectChecker

MAX_PREAMBLE_FILES = 20
WARMUP_DELAY = 1.5  # seconds after start-up before the code index is warmed
log = logging.getLogger("pcoder.wiring")


def _warm_index(index: CodeIndex) -> None:
    try:
        index.refresh()
    except Exception:
        log.exception("background index warm-up failed")


@dataclass
class Runtime:
    """Everything one conversation needs, plus the hooks interfaces call."""

    cfg: LLMConfig
    root: Path
    loop: AgentLoop
    session: ActiveSession
    todos: TodoStore
    workspace: Workspace
    ledger: Ledger
    jobs: JobManager
    mcp: McpManager | None = None
    lsp: LspManager | None = None
    agents: BackgroundAgents | None = None
    closers: list[Callable[[], None]] = field(default_factory=list)

    def save(self) -> None:
        self.session.save(self.loop.messages, self.loop.usage_total, self.loop.mode)

    def resume(self, session_id: str | None = None) -> bool:
        """Load a saved conversation (the folder's newest by default) into the loop."""
        loaded = self.session.store.load(self.root, session_id)
        if loaded is None:
            return False
        self.loop.load_messages(loaded.messages)
        self.loop.usage_total = {**ZERO_USAGE, **loaded.usage}
        self.session.id = loaded.id
        if loaded.mode == "plan":
            self.loop.enter_plan_mode()
        else:
            self.loop.leave_plan_mode()
        return True

    async def start_mcp(self) -> list[str]:
        """Connect the MCP servers from ~/.pcoder/mcp.json and give their tools to the agent."""
        if self.mcp is None:
            return []
        status = await self.mcp.start()
        self.loop.add_tools(self.mcp.tools(), self.mcp.plan_safe_names())
        return status

    async def stop_mcp(self) -> None:
        if self.mcp is not None:
            await self.mcp.stop()

    def new_conversation(self) -> None:
        """Start a fresh conversation; the old one stays saved and can be resumed."""
        self.loop.reset()
        self.loop.leave_plan_mode()
        self.session.start_new()

    def close(self) -> None:
        for closer in self.closers:
            with contextlib.suppress(Exception):  # shutting down: one failure must not block the rest
                closer()


def build_runtime(
    cfg: LLMConfig, root: Path, approve: Any, ask: Any, session: ActiveSession | None = None,
    state_dir: Path | None = None, background: bool = True,
) -> Runtime:
    """state_dir keeps sessions, the code index and job logs somewhere private (used by evals);
    by default they live under ~/.pcoder. background=False turns off background research helpers
    (one-shot runs end before a helper could report back)."""
    register_secret(cfg.api_key)
    preload_tokenizer()  # about half a second; loads while the rest is built
    workspace = Workspace(root)
    sessions_dir = (state_dir / "sessions") if state_dir else SESSIONS_DIR
    session = session or ActiveSession(root, base=sessions_dir)
    todos = TodoStore(todo_path(root, sessions_dir))
    ledger = Ledger()
    checker = ProjectChecker(workspace)
    jobs = JobManager(workspace.root, (state_dir / "jobs") if state_dir else JOBS_DIR)
    # Re-scan the folder at most once a second unless the agent itself wrote a file; scans of a big
    # repository take tens of milliseconds and every code tool asks for one.
    index = CodeIndex(workspace.root, (state_dir / "index") if state_dir else INDEX_DIR,
                      min_refresh_interval=1.0)
    workspace.on_change.append(lambda _rel: index.mark_dirty())
    # Index the project in the background, so the first request does not wait for the scan. It
    # starts a moment later: Python threads share one CPU lock, and starting it at once would
    # slow down the start-up it is meant to hide.
    warmup = threading.Timer(WARMUP_DELAY, _warm_index, args=(index,))
    warmup.name, warmup.daemon = "index-warmup", True
    warmup.start()
    skills_dir = (state_dir / "skills") if state_dir else (cfg.skills_dir or SKILLS_DIR)
    lsp = LspManager(workspace.root)

    def on_usage(prompt: int, completion: int, cached: int, cost_micro: int) -> None:
        ledger.record(str(root), cfg.model, prompt, completion, cached, cost_micro)

    def embed_usage(prompt: int, completion: int, cached: int, cost_micro: int) -> None:
        ledger.record(str(root), f"embed:{cfg.embed_model or cfg.embed_backend}", prompt, completion,
                      cached, cost_micro)

    def vision_usage(prompt: int, completion: int, cached: int, cost_micro: int) -> None:
        ledger.record(str(root), cfg.vision_model, prompt, completion, cached, cost_micro)

    embedder = build_embedder(cfg.embed_backend, cfg.embed_model, cfg.base_url, cfg.api_key, embed_usage)
    semantic = SemanticSearch(index, embedder) if embedder is not None else None
    vision = ImageAnalyzer(cfg.base_url, cfg.api_key, cfg.vision_model, vision_usage)
    tools = build_tools(workspace, approve, ask=ask, todos=todos, archive=session,
                        index=index, jobs=jobs, skills_dir=skills_dir, lsp=lsp,
                        semantic=semantic, vision=vision)

    def budget_check() -> str | None:
        spent = ledger.spent_today()
        if spent >= cfg.daily_token_budget:
            return (f"daily token budget reached ({spent:,} / {cfg.daily_token_budget:,}). "
                    "Raise PCODER_DAILY_TOKEN_BUDGET in .env or try again tomorrow.")
        return None

    def preamble() -> str:
        """Facts a summary must not lose: open todos, changed files, where the archive is."""
        parts = []
        if todos.items:
            parts.append("Todo list:\n" + todos.read())
        files = sorted(workspace.session_touched)[:MAX_PREAMBLE_FILES]
        if files:
            parts.append("Files changed so far: " + ", ".join(files))
        parts.append("Older messages are archived: use recall_context(query) to look up details.")
        return "\n".join(parts)

    adapter = build_adapter(cfg)
    holder: dict[str, AgentLoop] = {}

    def sub_usage(prompt: int, completion: int, cached: int, cost_micro: int) -> None:
        """The research helper's tokens count toward this conversation's totals and the ledger."""
        holder["loop"]._count_usage({"prompt_tokens": prompt, "completion_tokens": completion,
                                     "cached_tokens": cached, "cost_micro": cost_micro})

    tools.append(make_dispatch_tool(
        lambda: LLMStreamer(adapter), tools, workspace.root, max_tokens=cfg.max_output_tokens,
        context_limit=cfg.context_limit, budget_check=budget_check, on_usage=sub_usage))
    agents = BackgroundAgents(
        Researcher(lambda: LLMStreamer(adapter), tools, workspace.root, max_tokens=cfg.max_output_tokens,
                   context_limit=cfg.context_limit, budget_check=budget_check, on_usage=sub_usage),
        enabled=background)
    tools.extend(make_background_tools(agents))
    job_news, agent_news = jobs.subscribe(), agents.subscribe()

    loop = AgentLoop(
        LLMStreamer(adapter),
        tools,
        system_prompt=build_system_prompt(workspace.root, list_skills(skills_dir)),
        max_tokens=cfg.max_output_tokens,
        context_limit=cfg.context_limit,
        token_budget=cfg.session_token_budget,
        on_turn_start=checker.turn_start,
        before_done=checker.check,
        budget_check=budget_check,
        on_usage=on_usage,
        summary_model=cfg.summary_model,
        plan_tools=READ_ONLY_TOOLS,
        on_compact=session.archive,
        preamble=preamble,
        pending_todos=lambda: sum(1 for t in todos.items if t.get("status") != "done"),
        notices=lambda: job_news() + agent_news(),
        context_hint=make_hint(workspace, index),
    )
    holder["loop"] = loop
    specs, notes = load_specs(USER_CONFIG, workspace.root)
    mcp = McpManager(specs, approve, notes=notes) if (specs or notes) else None
    return Runtime(cfg, root, loop, session, todos, workspace, ledger, jobs, mcp, lsp, agents,
                   closers=[agents.cancel_all, warmup.cancel, lambda: warmup.join(5), jobs.close, lsp.close,
                            ledger.close])
