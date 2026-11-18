"""System clipboard access (the terminal UI needs both directions).

Windows uses the Win32 API directly, macOS uses pbcopy/pbpaste, Linux uses wl-clipboard,
xclip or xsel if installed. Every function fails soft: no clipboard means empty text / False.
"""

from __future__ import annotations

import shutil
import subprocess
import sys

TIMEOUT = 5


def _read_windows() -> str:
    import ctypes
    from ctypes import wintypes

    cf_unicodetext = 13
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32  # type: ignore[attr-defined]
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [wintypes.HANDLE]
    if not user32.OpenClipboard(None):
        return ""
    try:
        handle = user32.GetClipboardData(cf_unicodetext)
        if not handle:
            return ""
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            return ""
        try:
            return ctypes.wstring_at(pointer)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def _run(argv: list[str], data: bytes | None = None) -> bytes | None:
    if shutil.which(argv[0]) is None:
        return None
    try:
        proc = subprocess.run(argv, input=data, capture_output=True, check=False, timeout=TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def read_clipboard() -> str:
    """Return the system clipboard text with normalised newlines ('' if unavailable)."""
    text = ""
    try:
        if sys.platform == "win32":
            text = _read_windows()
        elif sys.platform == "darwin":
            text = (_run(["pbpaste"]) or b"").decode("utf-8", errors="replace")
        else:
            for argv in (["wl-paste", "--no-newline"], ["xclip", "-selection", "clipboard", "-o"],
                         ["xsel", "--clipboard", "--output"]):
                out = _run(argv)
                if out is not None:
                    text = out.decode("utf-8", errors="replace")
                    break
    except Exception:  # noqa: BLE001 - a broken clipboard must never crash the UI
        return ""
    text = text.lstrip("﻿")  # a byte-order mark is not content
    return text.replace("\r\n", "\n").replace("\r", "\n")


def write_clipboard(text: str) -> bool:
    """Put text on the system clipboard. Returns whether a method succeeded."""
    try:
        if sys.platform == "win32":
            # clip.exe expects UTF-16 little-endian; a BOM here would be pasted as a hidden character
            return _run(["clip"], text.encode("utf-16-le")) is not None
        if sys.platform == "darwin":
            return _run(["pbcopy"], text.encode("utf-8")) is not None
        for argv in (["wl-copy"], ["xclip", "-selection", "clipboard"],
                     ["xsel", "--clipboard", "--input"]):
            if _run(argv, text.encode("utf-8")) is not None:
                return True
    except Exception:  # noqa: BLE001
        return False
    return False
