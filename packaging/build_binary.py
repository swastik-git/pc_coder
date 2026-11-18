"""Build a single-file executable of pcoder with PyInstaller.

    python packaging/build_binary.py            builds dist/pcoder.exe (or dist/pcoder)
    python packaging/build_binary.py --check    builds, then runs --version and --doctor on it

Needs `pip install pyinstaller` (build machine only). The result does not need Python installed;
settings still come from a .env file (next to where you run it, in ~/.pcoder, or in the project).
Build on the operating system you want to run it on: the file is not portable between systems.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "binary"
BUNDLE = BUILD / "tiktoken_cache"

# Packages that load code or data by name at run time, which PyInstaller cannot see by itself.
COLLECT_ALL = ["tree_sitter", "tree_sitter_javascript", "tree_sitter_typescript", "tree_sitter_go",
               "tiktoken_ext", "textual", "rich", "certifi", "ddgs", "pypdf"]
HIDDEN = ["tiktoken_ext.openai_public", "PIL.Image", "mcp", "mcp.client.stdio", "mcp.client.session",
          "mcp.types", "mcp.shared.session"]
EXCLUDE = ["tkinter", "matplotlib", "IPython", "pytest", "mypy", "ruff", "mcp.cli"]  # never needed at run time


def bundle_tiktoken_encoding() -> None:
    """Download the cl100k_base token file once into the build folder so it can ship inside the exe."""
    BUNDLE.mkdir(parents=True, exist_ok=True)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(BUNDLE)
    try:
        import tiktoken

        tiktoken.get_encoding("cl100k_base")
    except Exception as exc:  # noqa: BLE001 - the build still works; counting falls back to characters
        print(f"warning: could not fetch the token file ({exc}); the exe will estimate by characters")
    files = [p for p in BUNDLE.iterdir() if p.is_file()]
    print(f"tiktoken files bundled: {len(files)}")


def pyinstaller_command(name: str) -> list[str]:
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile",
           "--name", name, "--distpath", str(ROOT / "dist"), "--workpath", str(BUILD / "work"),
           "--specpath", str(BUILD), "--paths", str(ROOT / "src"),
           "--add-data", f"{BUNDLE}{os.pathsep}tiktoken_cache",
           "--collect-data", "pcoder"]
    for package in COLLECT_ALL:
        cmd += ["--collect-all", package]
    for module in HIDDEN:
        cmd += ["--hidden-import", module]
    for module in EXCLUDE:
        cmd += ["--exclude-module", module]
    cmd.append(str(ROOT / "packaging" / "entry.py"))
    return cmd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="pcoder")
    parser.add_argument("--check", action="store_true", help="run --version and --doctor on the result")
    args = parser.parse_args()
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("PyInstaller is not installed: pip install pyinstaller", file=sys.stderr)
        return 2
    if BUILD.exists():
        shutil.rmtree(BUILD)
    bundle_tiktoken_encoding()
    result = subprocess.run(pyinstaller_command(args.name), cwd=ROOT, check=False)
    if result.returncode != 0:
        return result.returncode
    exe = ROOT / "dist" / (args.name + (".exe" if sys.platform == "win32" else ""))
    if not exe.is_file():
        print(f"build finished but {exe} is missing", file=sys.stderr)
        return 1
    print(f"built {exe} ({exe.stat().st_size / 1_000_000:.0f} MB)")
    if args.check:
        for extra in (["--version"], ["--doctor"]):
            check = subprocess.run([str(exe), *extra], capture_output=True, text=True, timeout=180,
                                   encoding="utf-8", errors="replace", check=False)
            print(f"$ {exe.name} {' '.join(extra)}  ->  exit {check.returncode}")
            print((check.stdout or check.stderr).strip()[:1200])
            if check.returncode not in (0, 2):  # 2 = settings missing, which is fine for a check
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
