Description: Learn an unfamiliar codebase fast: map it, trace one real flow end to end, save what you learn

Load this when starting work in a repository you have not seen, or when asked "how does X work" or
"where should this change go". The goal is a correct mental model in a few steps, written down so
the next conversation does not start from zero.

## 1. The map
- `project_map`: languages, folders, entry points, busiest files.
- `project_info`: how to test, lint and build it.
- Read the README and any AGENTS.md / CONTRIBUTING / docs index. Note the run and test commands.
- `git_log` (recent 20) shows what is actively changing.

## 2. Trace one real flow end to end
- Pick the flow the task is about (an API request, a CLI command, a page load, a job).
- Start at its entry point (route table, `main`, CLI parser, event handler). Follow each call with
  `lsp` action `definition`; use `code_outline` to skim a file before reading it whole.
- Write the path down as a short chain: `routes.py:42 handle_order -> services/orders.py:88 create
  -> repo/orders.py:30 insert -> db`.
- Note where data is validated, where errors are handled, where state is stored.

## 3. Fill the gaps without filling your context
- Side questions ("how is auth done?", "where is config loaded?") go to `dispatch_agent_background`
  so you keep working; read the answers with `agent_status`.
- `find_code` finds code by describing it ("retry with backoff"); `related_files` shows what a file
  imports and what imports it.

## 4. Save what you learned
- Record lasting facts with `update_context` (stored in PCODER.md and loaded in every new
  conversation): how to run and test, the main flow chain, where things live, conventions you
  noticed. Keep each section short; no secrets.

## 5. Answer or plan
- Explain with file:line references, not general statements.
- For a change: say which files it touches, what could break (callers from `lsp` `references`), and
  how it will be tested. For anything large, use plan mode first.
