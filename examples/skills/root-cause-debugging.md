Description: Find the real cause of a bug before fixing it: reproduce, narrow down, prove, then fix with a regression test

Load this for any bug that is not obvious at a glance, a failing test you do not understand, or
"it used to work". The rule: no fix until you can explain the cause and show it with a failing test.

## 1. Reproduce
- Get the exact failure: run the failing test (`run_tests` with a target) or the command the user
  gave. Copy the real error message and stack trace; do not work from a paraphrase.
- If you cannot reproduce it, say so and ask for the missing detail (input, version, environment)
  with `ask_user` instead of guessing.

## 2. Read the evidence
- In a stack trace, find the first frame in this project's code (not the library). Read that code
  with `read_file` around the line, then `lsp` action `definition` / `references` on the values it uses.
- Check what changed recently: `git_log` and `git_blame` on the failing lines. A recent change near
  the failure is the first suspect.

## 3. Narrow it down
- Make the failing case smaller: fewer inputs, a shorter file, one test instead of the suite.
- "It used to work": find the commit with `git bisect` via `run_shell`
  (`git bisect start`, `git bisect bad`, `git bisect good <commit>`, then a test command at each step,
  and `git bisect reset` at the end).
- Use one hypothesis at a time. Write it down in the todo list (`todo_write`), test it with the smallest
  check (a print, a tiny script, one assertion), and record whether it held.

## 4. Prove the cause
- Write a test that fails because of the bug, and run it to see it fail for the right reason.
- If you cannot write that test, you have not found the cause yet; go back to step 3.

## 5. Fix and confirm
- Make the smallest change that fixes the cause, not the symptom. Do not hide it with a broad
  try/except, a retry, or a special case for the one failing input.
- Run the new test, then the whole related test suite (`run_tests`), then `run_lint`.
- Search for the same mistake elsewhere (`search_content`, `find_references`) and fix or report it.

## Report
Say what the cause was (one or two sentences, with file:line), how you proved it, what you changed,
and which tests now cover it.
