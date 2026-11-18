"""Static model catalog loaded from catalog.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources


@dataclass(frozen=True)
class ModelInfo:
    id: str
    display_name: str
    context_length: int
    input_usd_per_mtok: float
    output_usd_per_mtok: float


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, ModelInfo]:
    raw = resources.files(__package__).joinpath("catalog.json").read_text(encoding="utf-8")
    entries = json.loads(raw)["models"]
    models = [ModelInfo(**entry) for entry in entries]
    return {m.id: m for m in models}


def get_model_info(model_id: str) -> ModelInfo | None:
    return load_catalog().get(model_id)
