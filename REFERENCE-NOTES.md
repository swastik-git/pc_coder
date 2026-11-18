# Reference notes: what a full coding agent needs

Companion to `# Personal Coder Blueprint.md`. It compares pcoder with the tool list and library
stack of another company's coding agent (shown to me as pasted text, not stored here). That agent
is a source of ideas only; its internal endpoints and enterprise tools do not apply.

Status as of version 0.2.0.

## 1. Tools: the reference vs pcoder

| Group | Reference | pcoder |
|---|---|---|
| Files | read, write, edit, multi_edit, list_dir, read_document | **all**; plus move_file, delete_file (asks), rename-all in edit; read_document reads PDF, docx, pptx, xlsx, odf, rtf, ipynb |
| Search | search_files, search_content, index search/outline/related, semantic search | find_files, search_content, **code_outline, find_definition, find_references, search_symbols, related_files, project_map**, find_code (embeddings + BM25) |
| Code intelligence | LSP hover/definition/references/symbols/diagnostics | **`lsp` (hover, definition, type_definition, implementation, references, symbols, diagnostics) and `rename_symbol`** over a small LSP client; the own symbol index is the fallback when no server is installed |
| Execution | run_shell, run_tests (pytest, go, cargo, maven, npm) | run_shell, run_tests (pytest, go, cargo, maven, gradle, .NET, npm/pnpm/yarn/bun, deno, rspec, rake, phpunit, mix, dart, make), run_lint, run_build, project_info, **run_background / list_jobs / job_output / stop_job** |
| Git | status, diff, log, blame | git_status, git_diff, git_log, git_blame |
| Web | web_search, web_fetch | web_search, web_fetch |
| Vision | analyze_image | **analyze_image** (separate vision model, default claude-haiku-5.5) |
| Agent infrastructure | dispatch_agent, recall_context, read_context_chunk, load_skill, todo_write/read, update_context, exit_plan_mode, ask_user | **dispatch_agent (+ dispatch_agent_background, agent_status, stop_agent), recall_context, read_context_chunk, load_skill, todo_write/read, ask_user, update_context (PCODER.md), plan mode (`/plan`)** |
| External tools | MCP client | **MCP client** (user config only) |
| Enterprise | internal API search, CI tools | not applicable |

Safety features beyond the reference list: secret redaction on every result, untrusted-content
fencing, secret-file denial, danger-only approvals, per-conversation and per-day spend limits with
real dollar cost, guards against loops, cut-off output and stalls, checks before "done".

## 2. Libraries

| Reference | pcoder |
|---|---|
| langchain-core / langchain-openai | raw `openai` SDK (no LangChain, by decision) |
| langchain-aws / boto3 | not needed |
| mcp | `mcp` (client, works with 1.x and 2.x) |
| agentic-tui (internal) | `textual` full-screen app, `rich` plain mode |
| multilspy (language servers) | own small LSP client (`lsp.py`, no dependency) plus the index with `ast` and tree-sitter |
| tiktoken | `tiktoken`, calibrated against the provider's real counts |
| numpy + embeddings | HTTP embeddings via the provider (default) or optional local `fastembed`; numpy optional |
| docling (documents) | `pypdf` + standard-library zip/XML readers |
| pillow (images) | `pillow` (downscaling before upload) |
| ripgrep | used when installed, Python fallback otherwise |
| ddgs, trafilatura | `ddgs`; page text with Python's built-in HTML parser |
| httpx | `httpx` |
| pyperclip | own `clipboard.py` (Win32 API, pbcopy, wl-clipboard/xclip) |
| langfuse, opentelemetry | rotating log file (`/log`), no tracing service |
| markdown-it-py | rich/Textual markdown |
| truststore | not used (only needed behind HTTPS-intercepting networks) |
| pytest, pytest-timeout | + `pytest-asyncio`; Textual pilot instead of `pyte` for UI tests |
| mypy | clean on all of `src` |
| import-linter, pyinstaller | not used |
| hatchling | `hatchling`, version read from `src/pcoder/__init__.py` |

## 3. Still open

- Verification of gopls, the TypeScript 5/6 language server, rust-analyzer, clangd and local embeddings
  (see `HANDOFF.md`), and of the Rust, Java and other toolchains.
- Not built (left out on purpose): browser automation, shell sandbox, security-report renderer,
  pasting images into the prompt.
