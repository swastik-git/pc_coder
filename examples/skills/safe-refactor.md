Description: Restructure code without changing what it does: pin behaviour with tests, move in small verified steps

Load this for renames, splitting or merging functions and modules, moving code, changing internal
data structures, or cleaning up duplication. The rule: behaviour stays exactly the same, and you can
prove it after every step.

## 1. Before changing anything
- State in one sentence what the refactor achieves and what must not change.
- Find everything that depends on the code: `lsp` action `references`, `find_references`,
  `related_files` (imports in both directions), and `search_content` for string uses (config keys,
  reflection, templates, docs) that the language server cannot see.
- Run the existing tests (`run_tests`) and note the result. If they already fail, stop and tell the
  user: a refactor on a red suite cannot be verified.
- If the code has no tests, write characterization tests first: tests that record what the code does
  now, including odd behaviour. They are the safety net.

## 2. Small steps
- One kind of change per step: rename, then move, then change a signature, never all at once.
- Renames: use `rename_symbol` (language-server rename across all files) instead of search and
  replace. Use `preview` first for wide renames.
- After every step: `run_tests` and `run_lint`. If anything fails, fix or undo that step before the
  next one. Do not stack steps on a broken state.
- Keep public interfaces (exported functions, API routes, CLI flags, file formats) unchanged. If one
  must change, keep the old name as a thin wrapper and say so.

## 3. Things that silently break
- Dynamic uses: `getattr`, reflection, dependency injection by name, string-built imports, routes.
- Serialized data: renamed fields in JSON, database columns, cache keys, saved files.
- Default values and argument order when moving parameters.
- Import cycles after moving code between modules.
- Tests that mock the old path or name.

## 4. Finish
- Read the whole diff with `git_diff`: it should contain only structural changes. Any behaviour
  change you find is a bug in the refactor.
- Run the full test suite and `run_build` if the project has a build.
- Report what moved where, what was renamed, and how behaviour was verified.
