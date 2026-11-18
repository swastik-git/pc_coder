Description: Write tests that catch real bugs: behaviour not internals, boundary cases, and proof they can fail

Load this when adding or fixing tests, or when a task says "add tests". The goal is tests that fail
when the code is wrong and pass when it is right, not tests that only raise coverage.

## Follow the project
- Use the existing test framework, folder layout, naming and fixtures. Read one or two existing test
  files first (`find_files` for `*test*`, then `read_file`). Run them with `run_tests`.
- Python: pytest (`test_*.py`, plain `assert`, fixtures, `pytest.mark.parametrize`).
  JavaScript/TypeScript: the project's runner (vitest, jest, node:test); `describe`/`it`/`expect`.
  Go: `*_test.go`, `testing.T`, table-driven tests with `t.Run(name, ...)`.

## What to test
- Behaviour through the public interface: inputs and outputs, effects a caller can see. Do not test
  private helpers or exact call sequences unless that is the contract.
- For each function, a table of cases:
  - the normal case
  - empty, one, many
  - boundaries: 0, -1, max, exactly at a limit, one past it
  - invalid input and the error it must produce
  - unicode, whitespace, very long strings where text is involved
  - order and duplicates where collections are involved
- For a bug fix: a test that reproduces the bug, named after the behaviour ("rejects negative
  quantities"), not the ticket.
- For parsers, encoders and maths, consider a property test (hypothesis, fast-check, Go fuzzing):
  round-trips, invariants, "never crashes".

## How to write them
- One behaviour per test, with a name that says what should happen.
- Arrange, act, assert. Assert on specific values, not just "no error" or "result is truthy".
- Mock only at system edges (network, clock, randomness, external services). Prefer real objects
  and temporary files or folders for everything else.
- No sleeps for timing; control the clock or wait for a condition. No dependence on test order or on
  the machine (paths, time zone, locale).

## Prove they work
- Every new test must be seen failing once: run it before the fix, or briefly break the code and
  run it, then restore. A test that cannot fail tests nothing.
- Run the whole suite at the end (`run_tests`) and report how many tests were added and what each
  group covers.
