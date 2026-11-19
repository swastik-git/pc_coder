"""Semantic code search: embeddings of every function/class, blended with keyword (BM25) ranking.

Two ways to get embeddings, neither needs a GPU or a large model download by default:
  * http   - an embeddings endpoint on your provider (OpenRouter: openai/text-embedding-3-small,
             about $0.02 per million tokens, so a 1000-function project costs well under a cent)
  * local  - fastembed (ONNX, CPU only, ~130 MB model download): pip install "pcoder[local-embed]"
Vectors are stored next to the code index in SQLite and only new or changed code is embedded.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from array import array
from collections.abc import Callable
from contextlib import closing
from typing import Any, Protocol

from pcoder.codeintel.index import TEST_PENALTY, CodeIndex, Hit, is_test_path

log = logging.getLogger("pcoder.semantic")

DEFAULT_HTTP_MODEL = "openai/text-embedding-3-small"
DEFAULT_LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
BATCH = 48
MAX_CHUNKS = 20_000
EMBED_PER_CALL = 700  # new chunks embedded during one search, so a first search stays quick
CHUNK_CHARS = 1800
RRF_K = 60
REQUEST_TIMEOUT = 60

UsageHook = Callable[[int, int, int, int], None]


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class EmbeddingError(Exception):
    """Embeddings could not be produced (no network, model not offered, package missing)."""


class HttpEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str, on_usage: UsageHook | None = None,
                 client: Any = None) -> None:
        import openai
        self.name = f"http:{model}"
        self._model = model
        self._on_usage = on_usage
        self._openai = openai
        self._given_client = client
        self._settings = (base_url, api_key)
        self._made: Any = None

    @property
    def _client(self) -> Any:
        """Built on first use: many sessions never search code by description."""
        if self._given_client is not None:
            return self._given_client
        if self._made is None:
            base_url, api_key = self._settings
            self._made = self._openai.OpenAI(base_url=base_url, api_key=api_key,
                                             timeout=REQUEST_TIMEOUT, max_retries=2)
        return self._made

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self._client.embeddings.create(model=self._model, input=texts)
        except self._openai.OpenAIError as exc:
            raise EmbeddingError(f"embeddings request to {self._model} failed: {exc}") from exc
        data = sorted(getattr(response, "data", None) or [], key=lambda d: d.index)
        if len(data) != len(texts):
            raise EmbeddingError(f"{self._model} returned {len(data)} vectors for {len(texts)} texts")
        usage = getattr(response, "usage", None)
        if usage is not None and self._on_usage:
            extra = getattr(usage, "model_extra", None) or {}
            cost = extra.get("cost")
            self._on_usage(getattr(usage, "prompt_tokens", 0) or getattr(usage, "total_tokens", 0) or 0,
                           0, 0, round(float(cost) * 1_000_000) if isinstance(cost, int | float) else 0)
        return [list(d.embedding) for d in data]


class LocalEmbedder:
    def __init__(self, model: str = DEFAULT_LOCAL_MODEL) -> None:
        self.name = f"local:{model}"
        self._model_name = model
        self._model: Any = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise EmbeddingError('local embeddings need fastembed: pip install "pcoder[local-embed]"') from exc
            try:
                self._model = TextEmbedding(model_name=self._model_name)
            except Exception as exc:
                raise EmbeddingError(f"could not load {self._model_name}: {exc}") from exc
        return [list(map(float, v)) for v in self._model.embed(texts)]


def build_embedder(backend: str, model: str | None, base_url: str, api_key: str,
                   on_usage: UsageHook | None = None) -> Embedder | None:
    """backend: 'http' (default), 'local' or 'off'."""
    backend = (backend or "http").lower()
    if backend == "off":
        return None
    if backend == "local":
        return LocalEmbedder(model or DEFAULT_LOCAL_MODEL)
    return HttpEmbedder(base_url, api_key, model or DEFAULT_HTTP_MODEL, on_usage)


# ----- vectors ----------------------------------------------------------------------------


def normalise(vec: list[float]) -> array[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return array("f", (x / norm for x in vec))


def _numpy() -> Any:
    try:
        import numpy
        return numpy
    except ImportError:
        return None


def cosine_rank(query: array[float], vectors: list[array[float]]) -> list[tuple[int, float]]:
    """(index, similarity) best first; vectors are unit length, so the dot product is the cosine."""
    if not vectors:
        return []
    np = _numpy()
    if np is not None:
        matrix = np.vstack([np.frombuffer(v, dtype=np.float32) for v in vectors])
        scores = matrix @ np.frombuffer(query, dtype=np.float32)
        order = np.argsort(-scores)
        return [(int(i), float(scores[i])) for i in order]
    scored = [(i, sum(a * b for a, b in zip(query, v, strict=False))) for i, v in enumerate(vectors)]
    scored.sort(key=lambda t: -t[1])
    return scored


def chunk_text(hit: Hit) -> str:
    s = hit.symbol
    head = f"{hit.path} {s.kind} {s.qualified}"
    return "\n".join(x for x in (head, s.signature, s.doc, s.snippet) if x)[:CHUNK_CHARS]


def fuse(rankings: list[list[int]], limit: int) -> list[int]:
    """Reciprocal rank fusion: items that rank well in several lists come first."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            score[item] = score.get(item, 0.0) + 1.0 / (RRF_K + rank + 1)
    return [i for i, _ in sorted(score.items(), key=lambda t: -t[1])[:limit]]


# ----- the search -------------------------------------------------------------------------


class SemanticSearch:
    def __init__(self, index: CodeIndex, embedder: Embedder) -> None:
        self.index = index
        self.embedder = embedder
        self.disabled_reason: str | None = None
        self._lock = threading.Lock()
        # Vectors already read from the database stay in memory: a search then reads only the
        # vectors of code that changed, not every vector of the project again.
        self._vectors: dict[str, array[float]] = {}
        with closing(index.connect()) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT NOT NULL, model TEXT NOT NULL,"
                         " vec BLOB NOT NULL, PRIMARY KEY (key, model))")

    def _key(self, text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def coverage(self) -> tuple[int, int]:
        """(chunks with a vector, chunks in the index)."""
        hits = self.index._all_symbols()[:MAX_CHUNKS]
        keys = {self._key(chunk_text(h)) for h in hits}
        have = self._stored(keys)
        return len(have), len(keys)

    def _stored(self, keys: set[str]) -> dict[str, array[float]]:
        missing = keys - self._vectors.keys()
        if missing:
            with closing(self.index.connect()) as conn:
                for key, vec in conn.execute("SELECT key, vec FROM embeddings WHERE model = ?",
                                             (self.embedder.name,)):
                    if key in missing:
                        arr = array("f")
                        arr.frombytes(vec)
                        self._vectors[key] = arr
        return {k: self._vectors[k] for k in keys if k in self._vectors}

    def _embed_missing(self, texts: dict[str, str]) -> int:
        """Embed up to EMBED_PER_CALL chunks that have no vector yet. Returns how many were added."""
        have = self._stored(set(texts))
        missing = [k for k in texts if k not in have][:EMBED_PER_CALL]
        added = 0
        for start in range(0, len(missing), BATCH):
            batch = missing[start:start + BATCH]
            vectors = self.embedder.embed([texts[k] for k in batch])
            unit = [normalise(v) for v in vectors]
            with closing(self.index.connect()) as conn, conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO embeddings (key, model, vec) VALUES (?,?,?)",
                    [(k, self.embedder.name, u.tobytes()) for k, u in zip(batch, unit, strict=True)])
            self._vectors.update(zip(batch, unit, strict=True))
            added += len(batch)
        return added

    def _prune(self, live: set[str]) -> None:
        with closing(self.index.connect()) as conn, conn:
            stale = [r[0] for r in conn.execute("SELECT key FROM embeddings WHERE model = ?",
                                                (self.embedder.name,)) if r[0] not in live]
            conn.executemany("DELETE FROM embeddings WHERE key = ? AND model = ?",
                             [(k, self.embedder.name) for k in stale])
        for key in [k for k in self._vectors if k not in live]:
            del self._vectors[key]

    def search(self, query: str, limit: int = 8) -> tuple[list[Hit], str]:
        """(hits, note). Blends meaning (embeddings) with keywords (BM25)."""
        self.index.refresh()
        hits = self.index._all_symbols()
        if not hits:
            return [], ""
        hits = hits[:MAX_CHUNKS]
        chunks = [chunk_text(h) for h in hits]  # built once per hit, not three times
        keys = [self._key(c) for c in chunks]
        texts = dict(zip(keys, chunks, strict=True))
        with self._lock:
            self._prune(set(texts))
            self._embed_missing(texts)
            query_vec = normalise(self.embedder.embed([query])[0])
            stored = self._stored(set(texts))
        have = [i for i, k in enumerate(keys) if k in stored]
        semantic = [have[i] for i, _ in cosine_rank(query_vec, [stored[keys[j]] for j in have])]
        keyword = [i for i, _ in self.index.keyword_model().top(query, 60) if i < len(hits)]
        fused = fuse([semantic[:60], keyword], limit * 3)
        ranked = []
        for position, i in enumerate(fused):
            hit = hits[i]
            hit.score = (1.0 / (position + 1)) * (TEST_PENALTY if is_test_path(hit.path) else 1.0)
            ranked.append(hit)
        ranked.sort(key=lambda h: -h.score)
        done, total = len(have), len(hits)
        note = "" if done >= total else f"(semantic index {done}/{total} chunks; it grows with each search)"
        return ranked[:limit], note

