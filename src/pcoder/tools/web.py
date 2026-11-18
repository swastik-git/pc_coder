"""Web search and page fetching. Results are external content: the loop fences them."""

from __future__ import annotations

import ipaddress
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx

from pcoder.tools.workspace import cap_output

MAX_BYTES = 1_000_000
FETCH_TIMEOUT = 20.0
PAGE_CHAR_CAP = 15_000
TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml")
SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}
BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "section"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in SKIP_TAGS:
            self._skip += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
    return "\n".join(line for line in lines if line)


def check_url(url: str) -> str:
    """Allow only http(s) URLs that do not point at this machine or private networks."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError("only http and https URLs are allowed")
    host = parsed.hostname or ""
    if not host:
        raise ValueError("URL has no host")
    if host.lower() in ("localhost",) or host.lower().endswith(".localhost"):
        raise ValueError("local addresses are not allowed")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return url  # a hostname; not resolved here
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
        raise ValueError("private or local network addresses are not allowed")
    return url


def fetch_page(url: str) -> str:
    check_url(url)
    with httpx.Client(
        follow_redirects=True, timeout=FETCH_TIMEOUT,
        headers={"User-Agent": "pcoder/0.1 (personal coding agent)"},
    ) as client:
        resp = client.get(url)
        resp.raise_for_status()
    ctype = resp.headers.get("content-type", "").lower()
    if ctype and not ctype.startswith(TEXT_TYPES):
        return f"not a text page (content-type {ctype.split(';')[0]}); skipped"
    body = resp.content[:MAX_BYTES].decode(resp.encoding or "utf-8", errors="replace")
    text = html_to_text(body) if "html" in ctype else body
    return cap_output(f"[{resp.url}]\n{text}", PAGE_CHAR_CAP)


def search(query: str, max_results: int = 5) -> str:
    try:
        from ddgs import DDGS
    except ImportError:
        return "web search is not installed; run: python -m pip install ddgs"
    max_results = max(1, min(int(max_results), 10))
    try:
        hits = DDGS().text(query, max_results=max_results)
    except Exception as exc:  # noqa: BLE001 - network/rate-limit errors go back to the model
        return f"search failed: {type(exc).__name__}: {exc}"
    if not hits:
        return "no results"
    lines = []
    for i, hit in enumerate(hits, 1):
        lines.append(f"{i}. {hit.get('title', '').strip()}\n   {hit.get('href', '')}\n   "
                     f"{hit.get('body', '').strip()}")
    return "\n".join(lines)
