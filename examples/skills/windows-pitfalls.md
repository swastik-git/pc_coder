Description: Windows pitfalls when a command, script, test run or build fails only on Windows

Load this when something works on Linux or macOS but fails on Windows, or when a command fails with
"not found", "No such file or directory", UnicodeEncodeError or odd line-ending diffs.

## Commands and shells
- `run_shell` uses cmd.exe on Windows: chain with `&&`, set a variable with `set NAME=value&& cmd`,
  there is no `export`, `ls`, `cat` or `rm -rf` (use `dir`, `type`, `rmdir /s /q`, or Python).
- npm, npx, tsc, pyright, yarn and pnpm are `.cmd` shims. From Python `subprocess` with a list of
  arguments, resolve them first with `shutil.which("npm")`; a bare `"npm"` raises FileNotFoundError.
- In a .bat file, `errorlevel 9009` means "command not found".
- To stop a process and its children: `taskkill /T /F /PID <pid>` (a plain kill leaves children running).

## Paths
- Paths are limited to 260 characters by default. pip (for example pyright's bundled stubs) and deep
  node_modules folders then fail with "No such file or directory" for a file that obviously exists.
  Fix: work in a short folder (`C:\dev\project`), or enable long paths once as administrator:
  `reg add HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled /t REG_DWORD /d 1 /f`
- `C:foo` (no backslash after the colon) is relative to the current folder on drive C, not `C:\foo`.
  Writing Windows paths through sed or regex replacements eats backslashes and produces exactly this;
  use forward slashes or Python raw strings (`r"C:\dev\x"`) instead.
- Python's `Path` accepts forward slashes on Windows; prefer them in scripts that must also run on Linux.

## Text, encoding and line endings
- The console may use cp1252: printing →, ✓ or emoji raises UnicodeEncodeError. Set `PYTHONUTF8=1`,
  or call `sys.stdout.reconfigure(encoding="utf-8")` at start-up.
- Always pass `encoding="utf-8"` when opening text files; the Windows default is not UTF-8.
- Keep a file's existing line endings. Use `newline=""` when the exact bytes matter. The git warning
  "LF will be replaced by CRLF" is harmless when `core.autocrlf=true`.

## Python environments
- The venv interpreter is `.venv\Scripts\python.exe` (Linux: `.venv/bin/python`); activate with
  `.venv\Scripts\activate`.
- `python` can be the Microsoft Store stub that only opens the Store; `py -3` works when the official
  installer was used.
- `pip install --user` puts commands in `%APPDATA%\Python\Python3XX\Scripts`, often not on PATH.

## Go and Node
- `go install` puts programs in `%USERPROFILE%\go\bin`; add it to PATH.
- After installing Go, Node or any tool, open a new terminal: running terminals keep the old PATH.

## Checklist for "works elsewhere, fails here"
1. Is the program a `.cmd` shim called without `shutil.which`?
2. Is a path longer than 260 characters, or missing a backslash after the drive letter?
3. Is output or a file being read or written without UTF-8?
4. Did CRLF line endings change a diff, a hash or a shell script?
5. Is the terminal older than the last tool install (stale PATH)?
