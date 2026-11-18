#!/usr/bin/env python3
"""Set up pcoder on a new machine, then start it.

Run it from the cloned repository:
    Windows:       setup.bat
    Linux / macOS: sh setup.sh        (or: python3 scripts/setup.py)

It asks which languages you will use, installs the matching language servers and tools, creates a
virtual environment (.venv) with pcoder in it, creates .env, runs `pcoder --doctor`, and starts
pcoder. Running it again is safe: it skips what is already in place.

It makes no paid model or embedding requests. The first search that uses embeddings makes them.

Options:
  --yes         accept the defaults without asking (and skip the API key prompt)
  --dry-run     print what would happen and change nothing
  --skip-start  do not start pcoder at the end
"""

from __future__ import annotations

import argparse
import getpass
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
WINDOWS = sys.platform == "win32"
VENV_PYTHON = VENV / ("Scripts" if WINDOWS else "bin") / ("python.exe" if WINDOWS else "python")
MIN_PYTHON = (3, 12)
DEFAULT_MODEL = "z-ai/glm-5.3-flash"

INSTALL_HINTS = {
    "node": {
        "win32": "winget install OpenJS.NodeJS.LTS",
        "darwin": "brew install node",
        "linux": "sudo apt install nodejs npm   (or your distribution's package manager)",
    },
    "go": {
        "win32": "winget install GoLang.Go",
        "darwin": "brew install go",
        "linux": "sudo apt install golang-go   (or download it from https://go.dev/dl/)",
    },
}


def platform_key() -> str:
    if WINDOWS:
        return "win32"
    return "darwin" if sys.platform == "darwin" else "linux"


def set_value(text: str, name: str, value: str) -> str:
    """Set NAME=value in a .env text: replace an active line, or add one at the end."""
    line = f"{name}={value}"
    pattern = re.compile(rf"^{re.escape(name)}=.*$", re.MULTILINE)
    if pattern.search(text):
        return pattern.sub(lambda _m: line, text, count=1)
    return text.rstrip("\n") + "\n" + line + "\n"


class Setup:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.failed: list[str] = []
        self.notes: list[str] = []

    # ----- helpers -------------------------------------------------------------------------

    def say(self, text: str = "") -> None:
        print(text, flush=True)

    def ask(self, question: str, default: bool) -> bool:
        if self.args.yes:
            return default
        hint = "[Y/n]" if default else "[y/N]"
        try:
            answer = input(f"{question} {hint} ").strip().lower()
        except EOFError:
            return default
        if not answer:
            return default
        return answer in ("y", "yes")

    def run(self, cmd: list[str], label: str, ok_codes: tuple[int, ...] = (0,)) -> bool:
        """Run a command in the project folder. A failure is reported and setup carries on."""
        shown = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        if self.args.dry_run:
            self.say(f"    [dry-run] {shown}")
            return True
        resolved = shutil.which(cmd[0]) or cmd[0]  # Windows needs npm.cmd, not npm
        self.say(f"    $ {shown}")
        try:
            code = subprocess.run([resolved, *cmd[1:]], cwd=ROOT, check=False).returncode
            if code in ok_codes:
                return code == 0
            raise subprocess.CalledProcessError(code, cmd)
        except (OSError, subprocess.CalledProcessError) as exc:
            self.say(f"    ! {label} did not finish ({exc}). Setup continues; the summary lists it.")
            self.failed.append(label)
            return False

    def missing(self, tool: str) -> None:
        self.say(f"    {tool} is not installed. Install it, then run setup again:")
        self.say(f"      {INSTALL_HINTS[tool][platform_key()]}")
        self.failed.append(f"{tool} is not installed")

    # ----- steps ---------------------------------------------------------------------------

    def check_python(self) -> None:
        if sys.version_info < MIN_PYTHON:
            found = sys.version.split()[0]
            sys.exit(f"pcoder needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer; this one is {found}.")
        self.say(f"Python {sys.version.split()[0]}: ok")

    def choose(self) -> dict[str, bool]:
        self.say("\nWhich languages will you use pcoder for? Each choice installs its tools.")
        return {
            "js": self.ask("  JavaScript / TypeScript?", False),
            "go": self.ask("  Go?", False),
            "py": self.ask("  Python?", True),
            "embed": self.ask("  Local code search with embeddings (no API calls; downloads a "
                              "~130 MB model the first time it is used)?", False),
        }

    def install_js(self) -> None:
        self.say("\nJavaScript / TypeScript")
        if not shutil.which("npm"):
            return self.missing("node")
        self.run(["npm", "install", "-g", "typescript", "typescript-language-server"],
                 "TypeScript language server (npm)")

    def install_go(self) -> None:
        self.say("\nGo")
        if not shutil.which("go"):
            return self.missing("go")
        self.run(["go", "install", "golang.org/x/tools/gopls@latest"], "gopls (Go language server)")

    def make_venv(self) -> bool:
        self.say("\nPython environment")
        if VENV_PYTHON.exists():
            self.say("    .venv already exists; reusing it")
            return True
        if self.run([sys.executable, "-m", "venv", str(VENV)], "creating .venv"):
            return True
        self.say("    On Debian or Ubuntu the venv module is separate: sudo apt install python3-venv")
        return False

    def install_packages(self, choices: dict[str, bool]) -> None:
        py = str(VENV_PYTHON)
        self.run([py, "-m", "pip", "install", "--upgrade", "pip"], "upgrading pip")
        extras = ["dev"] + (["local-embed"] if choices["embed"] else [])
        self.run([py, "-m", "pip", "install", "-e", f"{ROOT}[{','.join(extras)}]"],
                 "installing pcoder")
        if choices["py"] and not self.run([py, "-m", "pip", "install", "pyright"],
                                          "pyright (Python language server)") and WINDOWS:
            self.say("    On Windows this is often the 260-character path limit: clone into a short folder")
            self.say("    such as C:\\dev\\pc_coder, or install it with: npm install -g pyright")

    def write_env(self, choices: dict[str, bool]) -> None:
        self.say("\nSettings (.env)")
        env_file = ROOT / ".env"
        if env_file.exists():
            self.say("    .env already exists; left as it is")
            return
        if self.args.dry_run:
            self.say("    [dry-run] create .env from .env.example, then ask for your API key")
            return
        text = (ROOT / ".env.example").read_text(encoding="utf-8")
        text = set_value(text, "PCODER_MODEL", DEFAULT_MODEL)
        if choices["embed"]:
            text = set_value(text, "PCODER_EMBEDDINGS", "local")
        key = "" if self.args.yes else self.read_key()
        if key:
            text = set_value(text, "PCODER_API_KEY", key)
        else:
            self.notes.append("Open .env and put your OpenRouter key in PCODER_API_KEY.")
        env_file.write_text(text, encoding="utf-8")
        self.say(f"    created .env (model {DEFAULT_MODEL})")

    def read_key(self) -> str:
        if not sys.stdin.isatty():
            return ""
        try:
            return getpass.getpass("  OpenRouter API key (hidden; press Enter to add it later): ").strip()
        except EOFError:
            return ""

    def install_skills(self) -> None:
        """Copy the example skills into ~/.pcoder/skills (never overwriting your own)."""
        source = ROOT / "examples" / "skills"
        files = sorted(source.glob("*.md")) if source.is_dir() else []
        if not files:
            return
        self.say("\nSkills")
        target = Path.home() / ".pcoder" / "skills"
        if not self.ask(f"  Copy {len(files)} example skill(s) into {target}? (yours are kept)", True):
            return
        for path in files:
            dest = target / path.name
            if dest.exists():
                self.say(f"    {path.name}: you already have it; kept yours")
            elif self.args.dry_run:
                self.say(f"    [dry-run] copy {path.name} to {target}")
            else:
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
                self.say(f"    copied {path.name}")

    def doctor(self) -> None:
        self.say("\nCheck")
        # Exit code 2 means a settings problem (on a first run: no API key yet). That is expected,
        # so it is a note, not a failure.
        if not self.run([str(VENV_PYTHON), "-m", "pcoder", "--doctor"], "pcoder --doctor",
                        ok_codes=(0, 2)) and not self.args.dry_run and not self.failed:
            self.notes.append("pcoder --doctor reported a settings problem (see above), usually the API key.")

    def summary(self) -> None:
        self.say("\n" + "-" * 60)
        if self.failed:
            self.say("Finished with problems:")
            for item in self.failed:
                self.say(f"  - {item}")
        else:
            self.say("Setup finished.")
        for note in self.notes:
            self.say(f"  * {note}")
        self.say("Run this script again any time; it skips what is already in place.")

    def start(self) -> None:
        if self.args.skip_start or self.args.dry_run:
            return
        if not self.ask("\nStart pcoder now?", True):
            return
        folder = ROOT
        if not self.args.yes:
            typed = input(f"Folder to work in [{ROOT}]: ").strip().strip('"')
            if typed:
                folder = Path(typed).expanduser().resolve()
        if not folder.is_dir():
            self.say(f"    not a folder: {folder}")
            return
        self.say("\nStarting pcoder. Ctrl+Q quits.")
        cmd = [str(VENV_PYTHON), "-m", "pcoder", "--cwd", str(folder)]
        try:
            subprocess.run(cmd, cwd=ROOT, check=False)
        except OSError as exc:
            self.say(f"    could not start pcoder: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Set up and start pcoder.")
    parser.add_argument("--yes", action="store_true", help="accept the defaults without asking")
    parser.add_argument("--dry-run", action="store_true", help="show the steps, change nothing")
    parser.add_argument("--skip-start", action="store_true", help="do not start pcoder at the end")
    args = parser.parse_args(argv)

    setup = Setup(args)
    setup.say("pcoder setup")
    setup.say(f"project folder: {ROOT}")
    if args.dry_run:
        setup.say("(dry run: nothing will be changed)")
    setup.check_python()
    choices = setup.choose()

    if choices["js"] or choices["go"]:
        setup.say("\nLanguage tools")
    if choices["js"]:
        setup.install_js()
    if choices["go"]:
        setup.install_go()

    if setup.make_venv():
        setup.install_packages(choices)
        setup.write_env(choices)
        setup.install_skills()
        setup.doctor()
    setup.summary()
    setup.start()
    return 1 if setup.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
