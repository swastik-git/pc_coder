"""A tiny language server for tests: speaks real LSP over stdio and answers from the file text.

Behaviour: the 'definition' of any word is the first line of the file containing 'def <word>';
references are every whole-word match; rename returns edits for those matches; hover reports the
word; diagnostics flag every line containing 'BAD'. It also asks the client for configuration, like
real servers do, and sends push diagnostics on open/change.
"""

import json
import re
import sys

docs: dict[str, str] = {}
version_seen: dict[str, int] = {}
out = sys.stdout.buffer
inp = sys.stdin.buffer


def send(msg):
    body = json.dumps(msg).encode()
    out.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    out.flush()


def read():
    length = None
    while True:
        line = inp.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            break
        k, _, v = line.decode().partition(":")
        if k.lower() == "content-length":
            length = int(v)
    return json.loads(inp.read(length))


def word_at(uri, pos):
    lines = docs[uri].splitlines()
    line = lines[pos["line"]]
    for m in re.finditer(r"\w+", line):
        if m.start() <= pos["character"] <= m.end():
            return m.group(0)
    return ""


def matches(uri, word):
    out_ = []
    for n, line in enumerate(docs[uri].splitlines()):
        for m in re.finditer(rf"(?<!\w){re.escape(word)}(?!\w)", line):
            out_.append({"start": {"line": n, "character": m.start()},
                         "end": {"line": n, "character": m.end()}})
    return out_


def diagnostics(uri):
    return [{"range": {"start": {"line": n, "character": 0}, "end": {"line": n, "character": 3}},
             "severity": 1, "code": "E1", "source": "fake", "message": "BAD thing"}
            for n, line in enumerate(docs[uri].splitlines()) if "BAD" in line]


while True:
    msg = read()
    if msg is None:
        break
    method = msg.get("method")
    mid = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        send({"id": 90, "method": "workspace/configuration", "params": {"items": [{"section": "python"}]}})
        send({"jsonrpc": "2.0", "id": mid, "result": {"capabilities": {
            "hoverProvider": True, "definitionProvider": True, "referencesProvider": True,
            "renameProvider": True, "documentSymbolProvider": True,
            "diagnosticProvider": {"interFileDependencies": False, "workspaceDiagnostics": False}
            if "--pull" in sys.argv else None}}})
    elif method == "textDocument/didOpen":
        td = params["textDocument"]
        docs[td["uri"]] = td["text"]
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
              "params": {"uri": td["uri"], "diagnostics": diagnostics(td["uri"])}})
    elif method == "textDocument/didChange":
        td = params["textDocument"]
        docs[td["uri"]] = params["contentChanges"][0]["text"]
        version_seen[td["uri"]] = td["version"]
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
              "params": {"uri": td["uri"], "diagnostics": diagnostics(td["uri"])}})
    elif method == "textDocument/hover":
        uri = params["textDocument"]["uri"]
        w = word_at(uri, params["position"])
        send({"jsonrpc": "2.0", "id": mid, "result": {"contents": {"kind": "markdown", "value": f"**{w}**: symbol"}}
              if w else None})
    elif method == "textDocument/definition":
        uri = params["textDocument"]["uri"]
        w = word_at(uri, params["position"])
        found = [n for n, line in enumerate(docs[uri].splitlines()) if f"def {w}" in line]
        res = [{"uri": uri, "range": {"start": {"line": n, "character": 4}, "end": {"line": n, "character": 4 + len(w)}}}
               for n in found]
        send({"jsonrpc": "2.0", "id": mid, "result": res})
    elif method == "textDocument/references":
        uri = params["textDocument"]["uri"]
        w = word_at(uri, params["position"])
        send({"jsonrpc": "2.0", "id": mid, "result": [{"uri": uri, "range": r} for r in matches(uri, w)]})
    elif method == "textDocument/documentSymbol":
        uri = params["textDocument"]["uri"]
        syms = []
        for n, line in enumerate(docs[uri].splitlines()):
            m = re.match(r"def (\w+)", line)
            if m:
                r = {"start": {"line": n, "character": 0}, "end": {"line": n, "character": len(line)}}
                syms.append({"name": m.group(1), "kind": 12, "range": r, "selectionRange": r})
        send({"jsonrpc": "2.0", "id": mid, "result": syms})
    elif method == "textDocument/rename":
        uri = params["textDocument"]["uri"]
        w = word_at(uri, params["position"])
        edits = [{"range": r, "newText": params["newName"]} for r in matches(uri, w)]
        send({"jsonrpc": "2.0", "id": mid, "result": {"changes": {uri: edits}}})
    elif method == "textDocument/diagnostic":
        uri = params["textDocument"]["uri"]
        send({"jsonrpc": "2.0", "id": mid, "result": {"kind": "full", "items": diagnostics(uri)}})
    elif method == "workspace/symbol":
        send({"jsonrpc": "2.0", "id": mid, "result": []})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": mid, "result": None})
    elif method == "exit":
        break
    elif mid is not None and method is None:
        pass  # a reply to our configuration request
    elif mid is not None:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "unsupported"}})
