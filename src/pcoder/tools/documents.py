"""read_document: PDF, Word, PowerPoint, Excel and notebooks as plain text for the model.

Office files are zip archives of XML, read with the standard library (no extra packages); PDFs use
pypdf, which is pure Python. Everything is size-limited because documents are untrusted input.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from pcoder.tools.workspace import WorkspaceError

MAX_FILE_BYTES = 40 * 1024 * 1024
MAX_MEMBER_BYTES = 30 * 1024 * 1024  # one XML part, uncompressed (zip bombs)
MAX_TOTAL_CHARS = 400_000  # extraction stops here
PAGE_CHARS = 20_000  # one answer
MAX_SHEET_ROWS = 300
MAX_SHEET_COLS = 40
SUPPORTED = (".pdf", ".docx", ".pptx", ".xlsx", ".ipynb", ".odt", ".odp", ".ods", ".rtf")

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _member(archive: zipfile.ZipFile, name: str) -> ET.Element:
    try:
        info = archive.getinfo(name)
    except KeyError as exc:
        raise WorkspaceError(f"not a valid document: missing {name}") from exc
    if info.file_size > MAX_MEMBER_BYTES:
        raise WorkspaceError(f"{name} is too large to read safely")
    try:
        return ET.fromstring(archive.read(info))
    except ET.ParseError as exc:
        raise WorkspaceError(f"{name} is damaged: {exc}") from exc


def _open_zip(path: Path) -> zipfile.ZipFile:
    try:
        return zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise WorkspaceError(f"{path.name} is not a valid Office file") from exc


# ----- Word ---------------------------------------------------------------------------------


def _para_text(p: ET.Element) -> str:
    parts = []
    for node in p.iter():
        if node.tag == f"{_W}t" and node.text:
            parts.append(node.text)
        elif node.tag == f"{_W}tab":
            parts.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
    return "".join(parts)


def _heading_level(p: ET.Element) -> int:
    style = p.find(f"{_W}pPr/{_W}pStyle")
    value = (style.get(f"{_W}val") if style is not None else "") or ""
    m = re.fullmatch(r"(?i)heading\s*(\d)|title", value)
    if not m:
        return 0
    return int(m.group(1)) if m.group(1) else 1


def read_docx(path: Path) -> str:
    with _open_zip(path) as z:
        root = _member(z, "word/document.xml")
    body = root.find(f"{_W}body")
    if body is None:
        return ""
    out: list[str] = []
    for el in body:
        if el.tag == f"{_W}p":
            text = _para_text(el).strip()
            if not text:
                continue
            level = _heading_level(el)
            numbered = el.find(f"{_W}pPr/{_W}numPr") is not None
            out.append(("#" * level + " " if level else ("- " if numbered else "")) + text)
        elif el.tag == f"{_W}tbl":
            rows = []
            for tr in el.iter(f"{_W}tr"):
                cells = [" ".join(_para_text(p).strip() for p in tc.iter(f"{_W}p")).strip()
                         for tc in tr.findall(f"{_W}tc")]
                rows.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
            if rows:
                out.append("\n".join(rows))
    return "\n\n".join(out)


# ----- PowerPoint ---------------------------------------------------------------------------


def read_pptx(path: Path) -> str:
    with _open_zip(path) as z:
        slides = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                        key=lambda n: int(re.search(r"(\d+)\.xml", n).group(1)))  # type: ignore[union-attr]
        out = []
        for number, name in enumerate(slides, 1):
            texts = []
            for p in _member(z, name).iter(f"{_A}p"):
                line = "".join(t.text or "" for t in p.iter(f"{_A}t")).strip()
                if line:
                    texts.append(line)
            notes_name = f"ppt/notesSlides/notesSlide{re.search(r'(\d+)\.xml', name).group(1)}.xml"  # type: ignore[union-attr]
            notes = ""
            if notes_name in z.namelist():
                notes = " ".join("".join(t.text or "" for t in p.iter(f"{_A}t")).strip()
                                 for p in _member(z, notes_name).iter(f"{_A}p")).strip()
            block = f"## Slide {number}\n" + "\n".join(texts)
            if notes:
                block += f"\n(notes: {notes})"
            out.append(block)
    return "\n\n".join(out)


# ----- Excel --------------------------------------------------------------------------------


def _col_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref.upper())
    n = 0
    for ch in letters.group(0) if letters else "A":
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path: Path, sheet: str | None = None) -> str:
    with _open_zip(path) as z:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in _member(z, "xl/sharedStrings.xml").iter(f"{_S}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_S}t")))
        workbook = _member(z, "xl/workbook.xml")
        rels = {r.get("Id"): r.get("Target", "")
                for r in _member(z, "xl/_rels/workbook.xml.rels").iter(f"{_PKG_REL}Relationship")}
        sheets = []
        for s in workbook.iter(f"{_S}sheet"):
            target = rels.get(s.get(f"{_R}id"), "")
            target = target.lstrip("/")
            sheets.append((s.get("name", "sheet"), target if target.startswith("xl/") else f"xl/{target}"))
        if sheet:
            wanted = [s for s in sheets if s[0].lower() == sheet.lower()]
            if not wanted:
                raise WorkspaceError(f"no sheet named {sheet!r}; sheets: {', '.join(n for n, _ in sheets)}")
            sheets = wanted
        out = []
        for name, member in sheets:
            rows: list[list[str]] = []
            total_rows = 0
            for row in _member(z, member).iter(f"{_S}row"):
                total_rows += 1
                if len(rows) >= MAX_SHEET_ROWS:
                    continue
                cells: dict[int, str] = {}
                for c in row.findall(f"{_S}c"):
                    kind = c.get("t")
                    v = c.find(f"{_S}v")
                    if kind == "s" and v is not None and v.text and v.text.isdigit():
                        idx = int(v.text)
                        value = shared[idx] if idx < len(shared) else ""
                    elif kind == "inlineStr":
                        value = "".join(t.text or "" for t in c.iter(f"{_S}t"))
                    else:
                        value = v.text if v is not None and v.text is not None else ""
                    if value != "":
                        cells[min(_col_index(c.get("r", "A1")), MAX_SHEET_COLS - 1)] = value
                if cells:
                    width = max(cells) + 1
                    rows.append([cells.get(i, "") for i in range(width)])
            lines = [f"## Sheet: {name} ({total_rows} rows)"]
            lines += ["| " + " | ".join(v.replace("|", "\\|").replace("\n", " ") for v in r) + " |"
                      for r in rows]
            if total_rows > MAX_SHEET_ROWS:
                lines.append(f"... {total_rows - MAX_SHEET_ROWS} more rows (ask for a sheet to see it)")
            out.append("\n".join(lines))
    return "\n\n".join(out)


# ----- OpenDocument -------------------------------------------------------------------------


def read_odf(path: Path) -> str:
    with _open_zip(path) as z:
        root = _member(z, "content.xml")
    out = []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in ("p", "h"):
            text = "".join(el.itertext()).strip()
            if text:
                out.append(("# " if tag == "h" else "") + text)
    return "\n".join(out)


# ----- notebooks and RTF --------------------------------------------------------------------


def read_ipynb(path: Path) -> str:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WorkspaceError(f"{path.name} is not a readable notebook: {exc}") from exc
    out = []
    for i, cell in enumerate(data.get("cells", []), 1):
        source = "".join(cell.get("source", []))
        kind = cell.get("cell_type", "code")
        out.append(f"### cell {i} ({kind})\n" + (f"```python\n{source}\n```" if kind == "code" else source))
        for output in cell.get("outputs", [])[:3]:
            text = output.get("text") or output.get("data", {}).get("text/plain") or ""
            text = "".join(text) if isinstance(text, list) else str(text)
            if text.strip():
                out.append("output:\n" + text[:1500])
    return "\n\n".join(out)


def read_rtf(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"\\'([0-9a-f]{2})", lambda m: bytes.fromhex(m.group(1)).decode("cp1252", "replace"), raw)
    raw = re.sub(r"\\(?:par|line)\b", "\n", raw)
    raw = re.sub(r"\\[a-zA-Z]+-?\d* ?|[{}]", "", raw)
    return re.sub(r"\n{3,}", "\n\n", raw).strip()


# ----- PDF ----------------------------------------------------------------------------------


def parse_pages(spec: str | None, total: int) -> list[int]:
    """'3', '2-5' or '1,4,7-9' -> zero-based page indexes, within the document."""
    if not spec:
        return list(range(total))
    wanted: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not m:
            raise WorkspaceError(f"bad page range {part!r}; use for example 3, 2-5 or 1,4,7-9")
        first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        if first < 1 or last < first:
            raise WorkspaceError(f"bad page range {part!r}")
        wanted.extend(i - 1 for i in range(first, min(last, total) + 1))
    if not wanted:
        raise WorkspaceError(f"the document has only {total} pages")
    return wanted


def read_pdf(path: Path, pages: str | None = None) -> str:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise WorkspaceError("reading PDFs needs the pypdf package: pip install pypdf") from exc
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):
                    raise WorkspaceError(f"{path.name} is password protected")
            except PyPdfError as exc:
                raise WorkspaceError(f"{path.name} is encrypted and cannot be read") from exc
        total = len(reader.pages)
        out = []
        size = 0
        for index in parse_pages(pages, total):
            try:
                text = (reader.pages[index].extract_text() or "").strip()
            except Exception as exc:  # noqa: BLE001 - one bad page must not hide the rest
                text = f"(page could not be read: {exc})"
            out.append(f"--- page {index + 1} of {total} ---\n{text or '(no text on this page: it may be a scan or image)'}")
            size += len(out[-1])
            if size > MAX_TOTAL_CHARS:
                out.append("... (stopped: use the pages argument for the rest)")
                break
        return "\n\n".join(out)
    except PyPdfError as exc:
        raise WorkspaceError(f"{path.name} is not a readable PDF: {exc}") from exc


# ----- entry point --------------------------------------------------------------------------


def extract(path: Path, pages: str | None = None, sheet: str | None = None) -> str:
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise WorkspaceError(f"unsupported document type {ext or path.name!r}; supported: "
                             + ", ".join(SUPPORTED) + ". Use read_file for plain text.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise WorkspaceError(f"{path.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    if ext == ".pdf":
        return read_pdf(path, pages)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".pptx":
        return read_pptx(path)
    if ext == ".xlsx":
        return read_xlsx(path, sheet)
    if ext == ".ipynb":
        return read_ipynb(path)
    if ext == ".rtf":
        return read_rtf(path)
    return read_odf(path)


def read_document(path: Path, rel: str, pages: str | None = None, sheet: str | None = None,
                  offset: int = 0) -> str:
    text = extract(path, pages, sheet)[:MAX_TOTAL_CHARS * 2]
    if not text.strip():
        return f"{rel}: no extractable text"
    offset = max(offset, 0)
    chunk = text[offset:offset + PAGE_CHARS]
    if not chunk:
        return f"{rel}: offset {offset} is past the end ({len(text)} characters)"
    end = offset + len(chunk)
    more = (f"\n[showing characters {offset}-{end} of {len(text)}; call again with offset={end}]"
            if end < len(text) else "")
    return f"{rel} ({len(text)} characters)\n{chunk}{more}"
