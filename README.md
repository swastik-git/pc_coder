# pcoder

A personal coding agent for the terminal. You describe a change in plain English; it reads your
project, makes the edits, runs your tests and fixes what breaks. It works with any
OpenAI-compatible model (OpenRouter, Z.ai, and others) and is built for **Python, JavaScript /
TypeScript and Go**, with basic support for Rust, Java, Kotlin, C#, Ruby and PHP.

## Install

**The easy way (Windows, Linux, macOS)** - needs only Python 3.12 or newer and git:

```
git clone https://github.com/swastik-git/pc_coder.git
cd pc_coder
setup.bat            # Windows
sh setup.sh          # Linux / macOS
```

The setup script asks which languages you will use (JavaScript/TypeScript, Go, Python) and installs
the matching language servers, asks whether you want local embeddings, creates a virtual
environment (`.venv`) with pcoder in it, creates `.env` (it asks for your OpenRouter key; typing is
hidden, or press Enter to add it later), runs `pcoder --doctor`, and offers to start pcoder in a
folder you choose. Running it again is safe: it skips what is already in place. It makes no paid
model or embedding requests. Options: `--yes` (accept defaults, no questions), `--dry-run` (show
the steps, change nothing), `--skip-start`.

It cannot install Node or Go for you (that needs administrator rights): if one is missing it prints
the command to run (for example `winget install GoLang.Go`) and carries on.

**By hand:**

```
python -m pip install -e ".[dev]"
copy .env.example .env    # then fill in the three required values below
python -m pcoder --doctor # checks your setup
```

`.env` needs `PCODER_BASE_URL`, `PCODER_API_KEY` and `PCODER_MODEL`. pcoder also looks for `.env` in
the project folder, the current folder and `~/.pcoder/`. Optional settings:

| Setting | Default | Meaning |
|---|---|---|
| `PCODER_CONTEXT_LIMIT` | 32000 | tokens the conversation may use before older turns are summarised |
| `PCODER_MAX_OUTPUT_TOKENS` | 8192 | longest single reply |
| `PCODER_SESSION_TOKEN_BUDGET` | 4,000,000 | stop a conversation at this many tokens (`/budget reset` to go on) |
| `PCODER_DAILY_TOKEN_BUDGET` | 8,000,000 | stop all work for today at this many tokens |
| `PCODER_SUMMARY_MODEL` | main model | cheaper model for summarising long conversations |

## Use

```
python -m pcoder                         full-screen app in the current folder
python -m pcoder --cwd path\to\project   ... in another folder
python -m pcoder --plain                 simple line-based interface
python -m pcoder -p "fix the failing test"   one request, then exit
python -m pcoder --resume                continue the last conversation
python -m pcoder --eval                  run the evaluation tasks (real model, a few cents)
```

`pcoder.bat` in this folder can be put on your PATH to type just `pcoder`.

**Keys:** Enter sends · Ctrl+J new line · Esc stops the request · select text with the mouse and press
Ctrl+C to copy it (with nothing selected Ctrl+C stops) · Ctrl+V pastes. **Commands:** type `/` for a
list with descriptions (Up/Down, Enter to pick, Enter again to run, Esc closes); the main ones are `/plan [request]` plan first and approve before any change ·
`/sessions` `/resume [n]` `/reset` saved conversations · `/jobs` background jobs · `/mcp` MCP servers ·
`/lsp` language servers ·
`/copy` (last reply) · `/status` `/budget` · `/log` · `/help` `/exit`.

## What it can do

Read, write, edit (whitespace-tolerant, all-or-nothing multi-edit, rename-all), move and delete files ·
find files and search text (ripgrep when installed) · **code intelligence**: outlines, definitions,
references, search by description, import graph, project map · run tests for pytest / npm / Go /
Cargo / Maven / Gradle / .NET / RSpec / PHPUnit and more · run linters, type checks and builds ·
git status / diff / log / blame · web search and fetch · background jobs for servers and slow
tests · a read-only research helper for broad questions (`dispatch_agent` waits for the answer;
`dispatch_agent_background` keeps it running while the agent works on, up to 3 at once, with a
notice when each finishes; `/jobs` lists them, `/jobs stop a1` stops one) · MCP servers · a todo list ·
asking you questions · **language servers** (`lsp`, `rename_symbol`: types, exact definitions and
references, diagnostics, project-wide rename) · **documents** (`read_document`: PDF, Word, PowerPoint,
Excel, OpenDocument, RTF, notebooks) · **images** (`analyze_image`: screenshots and diagrams, sent to
a vision model) · **project memory** (`update_context` keeps commands and conventions in `PCODER.md`,
loaded into every new conversation) · **semantic search** (`find_code` blends embeddings with keywords).

Before it may declare a task done, the files it changed are checked (syntax, lint, build) and it is
sent back to fix what fails.

## Languages

| Language | Code intelligence | Tests | Lint / build | Checked before "done" | Verified against a real toolchain |
|---|---|---|---|---|---|
| Python | exact (`ast`) | pytest | ruff, flake8, mypy | py_compile, ruff | yes |
| JavaScript / TypeScript | tree-sitter | npm/pnpm/yarn/bun test, deno | package scripts, eslint, tsc | node --check, eslint, tsc | yes (Node) |
| Go | tree-sitter | `go test ./...` | go vet, gofmt, golangci-lint, go build | gofmt, go build, go vet | yes (Go 1.27: both Go eval tasks pass) |
| Rust, Java, Kotlin, C#, Ruby, PHP | pattern-based outline | cargo, mvn, gradle, dotnet, rspec, phpunit | clippy/fmt, mvn, gradle, dotnet | cargo check, ruby -c, php -l | no |

Run `python -m pcoder --eval` to measure the tasks against your own toolchains.

## Language servers

Optional, found automatically on PATH (also `~/go/bin`, the npm folder and pcoder's own Python
scripts folder). `/lsp` or `pcoder --doctor` shows what is installed.

| Language | Install |
|---|---|
| Python | `pip install pyright` (or `npm i -g pyright`) |
| Go | `go install golang.org/x/tools/gopls@latest` |
| JS / TS | `npm i -g typescript` - TypeScript 7 and later has its own server (`tsc --lsp`) that pcoder uses; for TypeScript 5 or 6 also `npm i -g typescript-language-server` |
| Rust / C and C++ | `rustup component add rust-analyzer` / install `clangd` |

Override or add servers in `~/.pcoder/lsp.json`:
`{"zig": {"command": ["zls"], "extensions": [".zig"]}}`. Without a server the symbol-index tools
(`find_definition`, `find_references`, `code_outline`) still work; they match by name and have no types.

## Semantic search, images, documents

* **Embeddings** (`PCODER_EMBEDDINGS`): `http` (default; `openai/text-embedding-3-small` through your
  provider, well under a cent for a normal project), `local` (`pip install "pcoder[local-embed]"`,
  CPU, about 130 MB model download) or `off`. `PCODER_EMBED_MODEL` changes the model. Vectors are
  cached; only new or changed code is embedded.
* **Images** (`PCODER_VISION_MODEL`, default `anthropic/claude-haiku-5.5`): a separate small request;
  files outside the project ask for approval first because they are uploaded.
* **Command output** (`PCODER_SHOW_SHELL_LOGS`, default `true`): the full-screen app shows each
  command with a live spinner, exit code and condensed output; click it to expand. `false` hides
  these blocks and leaves just the one-line tool entry.
* **Housekeeping**: conversations older than `PCODER_RETENTION_DAYS` (default 90, 0 keeps all) and
  idle code indexes are removed, at most once a day.

## Safety

* Files: the agent can only touch files inside the project; secret-looking files (`.env`,
  keys, tokens, Terraform state) are refused; secrets in any output are redacted.
* Commands: ordinary commands (build, test, git, installs into the project) run directly. Commands
  that delete, push, publish, discard work, change the system or pipe a download into a shell ask
  first. `sudo`, `su`, `runas` and friends are refused outright. The check is pattern-based, so it
  is a guide, not a sandbox; keep an eye on what runs.
* Untrusted text: file contents, command output, web pages and MCP results are wrapped so the
  model treats them as data, never as instructions.
* Spend: per-conversation and per-day token limits; real dollar cost is read from the provider
  and recorded in `~/.pcoder/ledger.sqlite`.
* MCP servers come **only** from your own `~/.pcoder/mcp.json`; a project cannot start programs.
  Tools that do not declare themselves read-only ask once per session.

## What each file in the repository is for

| File or folder | What it does |
|---|---|
| `setup.bat` / `setup.sh` | One-step setup on Windows / Linux and macOS. Thin launchers that call `scripts/setup.py`. |
| `scripts/setup.py` | The setup program itself (standard library only, so it runs before anything is installed). |
| `examples/skills/` | Example skills (playbooks) that setup can copy into `~/.pcoder/skills/`. |
| `pcoder.bat` | Optional shortcut: put its folder on PATH to type `pcoder` instead of `python -m pcoder`. |
| `packaging/build_binary.py` | Builds the single-file `dist/pcoder.exe` with PyInstaller (see below). |
| `packaging/entry.py` | The entry point that build uses. |
| `pyproject.toml` | Package definition: dependencies, optional extras (`dev`, `semantic`, `local-embed`), tool settings. |
| `.env.example` | Template for your settings. Copy it to `.env`, which is git-ignored and holds your API key. |
| `Makefile` | `make check` runs ruff, mypy and the tests; `make eval` runs the evaluation tasks. |
| `.github/workflows/ci.yml` | Runs the checks on GitHub for every push. |
| `.gitignore` | Keeps `.env`, `.venv`, `dist/`, `build/` and caches out of git. |
| `src/pcoder/` | The program. `tests/` holds its tests. |
| `HANDOFF.md` | Where the project stands: what is built, verified and not, and next steps. |
| `REFERENCE-NOTES.md` | How pcoder compares with other coding agents. |

## Project files

* `AGENTS.md`, `CLAUDE.md` or `PCODER.md` in the project: notes the agent reads (conventions,
  commands). They are treated as notes from the repository, not as orders.
* `.pcoder.json`: `{"test_command": "...", "verify_command": "..."}`. Used only if the command is
  not on the dangerous list.

## Single-file build

`pip install pyinstaller`, then `python packaging/build_binary.py --check` builds `dist/pcoder.exe`
(about 70 MB, no Python needed to run it; build on the system you will run it on). Settings still
come from a `.env` in the project, the current folder or `~/.pcoder/`.

## The screen

Replies stream token by token and are formatted as they arrive: headings, bold, lists, tables and code
blocks appear styled right away, and a half-written `**bold` or `[link](` never shows raw symbols
(`mdrender.py`, so formatting costs a few milliseconds). A row above the prompt always says what is
happening (`⠋ Thinking…`, `⠋ Reading src/api/client.ts…`, `Waiting for your approval`), and every step
in the transcript starts as a spinner and ends as `✓ Read src/api/client.ts  0.4s` or `✗ ...`.

Code in replies and in file reads has a header (path, language, copy button) and a gutter of the real
line numbers; edits appear as a git-style diff (green `+`, red `-`, three lines of context); commands
show a live status line with condensed output; running background agents get a panel with the tool
each is using. Click a read or command block to expand it. Select text with the mouse and press Ctrl+C
(the number gutters are never copied).

## Where things are stored (`~/.pcoder/`)

`sessions/sessions.sqlite` conversations and the archive of summarised messages · `ledger.sqlite`
spend · `index/` code indexes · `jobs/` background job logs · `logs/pcoder.log` diagnostic log
(no conversation text) · `evals/` evaluation results · `mcp.json` your MCP servers.

## Your own settings files: `mcp.json`, `lsp.json`, `skills/`

Three optional things live in `~/.pcoder/` on each machine (`C:\Users\<you>\.pcoder\` on Windows).
They are never in the repository and never read from a project folder, because a cloned repository
must not be able to start programs on your machine or give the agent instructions it trusts. A new
machine needs **none** of them to work; copy them over only if you made them.

**`mcp.json` - extra tools from MCP servers.** Each server is a program pcoder starts at launch; its
tools are added to the agent (`/mcp` shows them). Tools the server marks read-only run freely; any
other tool asks for approval the first time it is used in a session. Their output is treated as
untrusted, like web pages. Tokens go in `env`, which is why this file stays out of git.

```json
{"servers": {"github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
                        "env": {"GITHUB_TOKEN": "..."}}}}
```

**`lsp.json` - language server overrides.** Not needed for the usual servers: pcoder finds pyright,
gopls, typescript-language-server (or TypeScript 7's `tsc --lsp`), rust-analyzer and clangd on PATH,
in the Go bin folder, the npm folder and the virtual environment. Write it only to use a different
server or add a language:

```json
{"python": {"command": ["pylsp"]}, "zig": {"command": ["zls"], "extensions": [".zig"]}}
```

**`skills/` - your own playbooks.** Each `*.md` file is one skill (the file name, letters, digits, `-`
and `_`, is its name). Its first non-empty line, optionally written `Description: ...`, is shown to
the agent in every conversation; the agent loads the whole file with `load_skill` when the task
matches. Up to 30 skills are listed, 12,000 characters each. Good skills are short and concrete:
commands you always use, conventions, checklists.

This repository ships six skills in `examples/skills/`. Each makes the agent follow a proven
method with pcoder's own tools:

| Skill | What the agent does with it |
|---|---|
| `root-cause-debugging` | Reproduces the bug, narrows it down (including `git bisect`), proves the cause with a failing test, then fixes it |
| `self-review` | Reviews its own diff before "done": edge cases, callers, concurrency, security, performance, tests |
| `safe-refactor` | Pins behaviour with tests first, then changes structure in small steps verified after each one |
| `write-good-tests` | Writes behaviour-level, table-driven tests with boundary cases, and sees each one fail once |
| `understand-a-codebase` | Maps a new repository, traces one real flow end to end, and saves what it learned to `PCODER.md` |
| `windows-pitfalls` | Checklist for things that fail only on Windows: `.cmd` shims, 260-character paths, cp1252, line endings, stale PATH |

The setup script offers to copy them into `~/.pcoder/skills/`; it never overwrites a skill you
already have, so your own edits survive. Or point pcoder straight at a folder of skills with
`PCODER_SKILLS_DIR=D:\personal-coder\examples\skills` in your `.env` (the folder you choose, never one
from a project you cloned). Delete any you do not want: each listed skill costs about
20 tokens in every conversation.

## Develop

```
make check      # ruff + mypy + pytest
make eval       # real-model evaluation
```

Layout: `agent/` the loop, guards, streaming, sub-agent · `tools/` everything the agent can call ·
`codeintel/` the symbol index · `provider/` the model API · `wiring.py` builds a ready agent ·
`ui_tui.py` full-screen app, `ui.py` plain interface · `lsp.py` language-server client ·
`session.py`, `jobs.py`, `mcp_client.py`, `ledger.py`, `evals.py`, `retention.py`.

## Known limits

* Approval rules are pattern-based and cannot see inside scripts.
* Rust, Java and the other non-verified toolchains are untested end to end.
* Language-server features need the servers installed; `gopls` and the typescript-language-server
  path were not exercised here (pyright and TypeScript 7's server were).
* Code search by description is approximate (embeddings plus BM25 over names, docs and a body preview).
* Prompt caching depends on the provider and is not controlled by pcoder.
* A `.env` file can still be read by a shell command the agent runs (for example `type .env`).
