# pcoder handoff

Use this file to pick the project up again. It says where things are, how to run them, what is
built and verified, what is not, and what to do next. `README.md` is the user guide;
`# Personal Coder Blueprint.md` is the original plan; `REFERENCE-NOTES.md` compares with other agents.

## Where things are

- Project: `D:\personal-coder` (code `src\pcoder`, tests `tests`, CI `.github\workflows\ci.yml`)
- Settings: `D:\personal-coder\.env` (holds the API key; git-ignored; never share it)
- Data: `~\.pcoder\` (sessions, ledger, index, jobs, logs, evals, `mcp.json`, `skills\`)
- Demo folders used earlier: `D:\pcoder-demo`, `D:\pcoder-demo-js`, `D:\pcoder-run2`, `D:\pcoder-run3`,
  `D:\pcoder-js2`, `D:\pcoder-plan` (safe to delete)

## Set up on a new machine

`setup.bat` (Windows) or `sh setup.sh` (Linux/macOS) after cloning: asks about JS/TS, Go, Python and local
embeddings, installs the language servers, creates `.venv`, installs pcoder, creates `.env`, runs the doctor and
offers to copy the example skills from `examples/skills/` into `~/.pcoder/skills/` and to start. Safe to rerun. `--yes`, `--dry-run`, `--skip-start` are supported. Only the Windows run was
tested; the Linux/macOS path is untested.

## Run

```
cd D:\personal-coder
python -m pcoder                 full-screen app          --plain simple interface
python -m pcoder -p "request"    one request              --resume continue last conversation
python -m pcoder --doctor        check setup              --eval   run evaluation tasks (real model)
make check                       ruff + mypy + pytest
```

## Status against the blueprint's 12 phases (version 0.2.0)

| # | Phase | State |
|---|---|---|
| 1 | Provider and streaming | Done. Retries with backoff, 180 s stall watchdog, Esc/Ctrl+C cancel (also stops running commands) |
| 2 | Agent loop | Done. Parallel read-only tool calls, sync tools run off the UI thread |
| 3 | File and search tools | Done. Whitespace-tolerant edits, atomic multi-edit, rename-all, line endings preserved, ripgrep when installed |
| 4 | Shell and git | Done. sudo/su/runas refused (incl. wrappers and `sh -c`), process-tree kill, foreground waits over 30 s refused, 200 KB capture cap |
| 5 | Guards and approvals | Done. Repeat breaker, error-fingerprint breaker, cut-off tool-call retry, bounded continuation, slow-progress nudge, plan mode, danger-only approvals |
| 6 | Context management | Done. Exact token counts (tiktoken, calibrated against real usage), summaries at 70% with archive, searchable archive (`recall_context`), summary keeps todos/changed files |
| 7 | Full-screen UI | Done (Textual). Not seen by eye in a real terminal; behaviour is covered by headless tests |
| 8 | Sessions and recovery | Done. SQLite (WAL, versioned migrations), many conversations per folder, `/sessions`, `/resume n`, history redrawn, old JSON imported |
| 9 | Code intelligence | Done. Own symbol index (SQLite, incremental) for Python (`ast`), JS/TS and Go (tree-sitter), patterns for Rust/Java/Kotlin/C#/Ruby/PHP (project_map, code_outline, find_definition, find_references, search_symbols, find_code, related_files) **plus language servers** (`lsp.py`; tools `lsp` and `rename_symbol`: hover, definition, type/implementation, references, symbols, diagnostics, project-wide rename; pyright, gopls, typescript-language-server or TypeScript 7 `tsc --lsp`, rust-analyzer, clangd; overrides in `~/.pcoder/lsp.json`) |
| 10 | Semantic search | Done: `find_code` blends embeddings (HTTP via the provider by default, or local fastembed, or off) with BM25 by rank fusion; vectors cached in the index database; falls back to keywords if embeddings fail |
| 11 | Background jobs and MCP | Done. Jobs with log files, deadlines, notices; MCP client for servers in `~/.pcoder/mcp.json` only |
| 12 | Packaging and hardening | Done: wheel builds and installs, mypy clean, seeded fuzz tests of the safety layers, CI file, README. **Not done:** PyInstaller binary, `uv tool install` (uv not installed here), CI never actually run |

Extra phases added: research sub-agent (`dispatch_agent`), lint/build/project_info tools, skills
(`~/.pcoder/skills/*.md`), diagnostic log (`/log`), evaluation harness (`--eval`), real dollar cost
from the provider, `read_document` (PDF/docx/pptx/xlsx/odf/rtf/ipynb), `analyze_image` (separate vision
model), `update_context` (`PCODER.md`, loaded into every prompt), auto-context (outlines of files and
symbols named in the request), recovery when the provider says the request was too big, duplicate
tool-output pruning, live streaming with an own streaming-safe Markdown renderer (`mdrender.py`; Textual's
Markdown widget took ~440 ms per update, so it is not used), a status row and per-step spinners, a richer screen (`ui_blocks.py`: code blocks with real line numbers, git-style
diffs, shell output blocks switchable with `PCODER_SHOW_SHELL_LOGS`, an active-agents panel), background research helpers (`dispatch_agent_background`, `agent_status`,
`stop_agent`; interactive sessions only), and daily housekeeping of old conversations and indexes (`retention.py`).

## Verified how

- Tests: see the count in the last `make check` (ruff and mypy clean). Real tools used in tests: Python,
  Node/npm, git, bash; a fake language server speaking real LSP over stdio; an MCP 2.x server over stdio.
- Real model (OpenRouter, glm-5.3-flash): `python -m pcoder --eval` passed 6/6 Python and JavaScript
  tasks (total $0.0099) and, with Go 1.27 installed, **go_bugfix and go_feature (2/2, $0.0054)**.
- Real language servers: **pyright**, **gopls** (Go 1.27) and **TypeScript 7 (`tsc --lsp`)** were driven through pcoder's own
  tools: hover, definition, references, symbols, diagnostics (real type errors) and a cross-file rename
  that the server then re-checked. Found and fixed on the way: Windows `file:///c%3A/` URIs, TypeScript 7
  having no `tsserver.js`, and "no symbol given" landing on the `def` keyword.
- Real embeddings (`openai/text-embedding-3-small` through OpenRouter) ranked the right function first
  for three descriptions where keyword search found nothing; a real vision call (`claude-haiku-5.5`) read
  text from a generated screenshot; cost about $0.00003.
- End to end with the model: it read a `.docx` spec, renamed a function with the language server and
  reported a remaining pyright type error. The first attempt exposed a misleading `language_path`
  argument (removed).

## NOT verified (be honest about these)

- the typescript-language-server path used for TypeScript 5/6 (only TypeScript 7's own server ran).
  rust-analyzer and clangd: command construction only.
- Rust, Java, Kotlin, C#, Ruby, PHP toolchains: detection and parsing only.
- The ripgrep search path (rg is not installed here; the Python fallback is what ran).
- Local embeddings (`fastembed`) were never installed or run.
- How the full-screen app looks and feels in your terminal (mouse selection, colours, Ctrl+J).
- The GitHub Actions workflow has never run.

## Not built (by choice)

- Browser automation, a sandbox for shell commands, a security-report renderer and pasting images into
  the prompt (the user chose to leave these for now), and `uv tool install` support.
- The single-file build is `packaging/build_binary.py` (PyInstaller). Verified: `--version`, `--eval-list`
  and a real model request with a tool call work from the exe; its full-screen mode was not launched.

## Settings

`PCODER_BASE_URL`, `PCODER_API_KEY`, `PCODER_MODEL` (required); `PCODER_CONTEXT_LIMIT` 32000,
`PCODER_MAX_OUTPUT_TOKENS` 8192, `PCODER_SESSION_TOKEN_BUDGET` 4,000,000, `PCODER_DAILY_TOKEN_BUDGET`
8,000,000, `PCODER_SUMMARY_MODEL` (optional; **not set yet**), `PCODER_VISION_MODEL`, `PCODER_EMBEDDINGS`
(`http`|`local`|`off`), `PCODER_EMBED_MODEL`, `PCODER_RETENTION_DAYS` (90).

Summary-model test (one small conversation, cost per summary): glm-5.3-flash $0.00049, openai/gpt-oss-20b
$0.00006, anthropic/claude-haiku-5.5 $0.00033. qwen/qwen3.7-flash and openai/gpt-5-nano returned EMPTY
summaries (hidden reasoning used the whole budget) - avoid. An empty summary never replaces the conversation
(it is retried on the main model, then the conversation is kept). Suggested: claude-haiku-5.5 for quality,
gpt-oss-20b for lowest cost.

## Security to-do

- The API key was pasted into the chat earlier. Rotate it on OpenRouter, then put the new key in `.env`.
- Approval rules are pattern-based (a guide, not a sandbox). A `.env` can still be read by a shell command
  such as `type .env`; the file tools refuse it.

## Next steps

1. Rotate the API key; optionally set `PCODER_SUMMARY_MODEL`.
2. Use it on a real project for a few days; note where it stumbles and add a matching eval task each time.
3. Use the `lsp` tool on real projects and note where it stumbles.
4. Install ripgrep (`winget install BurntSushi.ripgrep.MSVC`) for faster search on big repos.
5. Push to a private GitHub repo to get CI running (`.env` is git-ignored).
6. Possible later work: a binary build, a shell sandbox, image paste in the TUI.

## Decisions made (so they are not re-argued)

- Textual full-screen app, `rich` for the plain mode.
- Approval asks only for dangerous commands, not every command (your request).
- Everything stays local except model calls and web search; nothing is published or pushed.
- Servers (MCP) and skills come only from your own `~/.pcoder/` folder, never from a project.
- The `.env` file is the only place for the API key.
