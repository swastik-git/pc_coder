Description: Review your own change like a strict reviewer before saying a task is done

Load this before finishing any change bigger than a few lines. pcoder already checks syntax, lint and
the build; this review is for the things those checks cannot see. Read the whole diff with `git_diff`
(or each changed file) and go through every section. Fix what you find, then review again.

## Correctness
- Does the change do what was asked, all of it, and nothing extra?
- Edge cases: empty input, one item, many items, very large input, zero and negative numbers,
  None/null/undefined, unicode and emoji, whitespace, duplicate keys.
- Off-by-one: loop bounds, slicing, ranges, pagination, inclusive versus exclusive ends.
- Errors: what happens when a file is missing, the network fails, the input is malformed? Errors
  should be raised or returned with a clear message, never swallowed silently.

## Callers and contracts
- Who calls the changed functions? Check with `lsp` action `references` (or `find_references`).
  Did a signature, return type, default or exception change break any of them?
- Public behaviour (APIs, CLI flags, file formats, config keys) must not change unless asked.

## Concurrency and state
- Shared mutable state, global variables, caches: can two calls interfere?
- Async code: is every awaitable awaited? Can a cancellation leave things half-done?
- Resources: are files, sockets and locks closed on every path (with/defer/finally)?

## Security
- Untrusted input reaching a shell command, SQL query, file path, template or `eval`? Use
  parameters, not string building; check paths stay inside their folder.
- No secrets, tokens or personal data in code, logs, error messages or tests.

## Performance
- A loop with a database call, network call or file read inside it (N+1)?
- Nested loops over large inputs (O(n^2)) where a set or dict would do?
- Reading a whole large file into memory when streaming would work?

## Tests
- Is there a test for the new behaviour and for the bug that was fixed?
- Would the test fail if the change were reverted? If not, it does not test the change.
- Run `run_tests` and `run_lint` one final time.

## Report
List what you checked, anything you fixed during the review, and any risk you chose to leave
(with the reason) so the user can decide.
