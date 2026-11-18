"""Entry point of the single-file build (PyInstaller). Not used when pcoder is pip-installed."""

import os
import sys
from pathlib import Path


def _prepare_frozen_environment() -> None:
    """A one-file executable unpacks to a temporary folder; point tiktoken at the encoding file
    that was bundled with it, so token counting stays exact without a network connection."""
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        cache = Path(bundle) / "tiktoken_cache"
        if cache.is_dir():
            os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache))


if __name__ == "__main__":
    _prepare_frozen_environment()
    from pcoder.cli import main

    raise SystemExit(main())
