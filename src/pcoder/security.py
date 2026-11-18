"""Output safety: redact secrets before they reach the model or the screen, and fence
content from files, commands and the web so the model treats it as data, not instructions."""

from __future__ import annotations

import re

_configured_secrets: set[str] = set()

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
     "[REDACTED:private-key]"),
    (re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}"), "[REDACTED:openrouter-key]"),
    (re.compile(r"sk-[A-Za-z0-9_\-]{20,}"), "[REDACTED:api-key]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED:aws-key]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"), "[REDACTED:github-token]"),
    (re.compile(r"(?i)authorization:\s*(bearer|basic)\s+\S+"), "Authorization: [REDACTED]"),
    (re.compile(r"(?i)\b(api[_-]?key|secret|token|password|passwd)\b(\s*[:=]\s*)(['\"]?)"
                r"([^\s'\"]{6,})"),
     r"\1\2\3[REDACTED]"),
]

# Matches the closing tag in any letter case and with stray spaces, e.g. "</ UNTRUSTED_content >".
_CLOSE_TAG = re.compile(r"<\s*/\s*untrusted_content", re.IGNORECASE)


def register_secret(value: str) -> None:
    """Remember a secret value (such as the API key) so it is never echoed back."""
    if value and len(value) >= 8:
        _configured_secrets.add(value)


def redact(text: str) -> str:
    for secret in _configured_secrets:
        text = text.replace(secret, "[REDACTED:configured-key]")
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def fence(source: str, text: str) -> str:
    """Wrap external content so the model can tell data apart from instructions."""
    safe = _CLOSE_TAG.sub("&lt;/untrusted_content", text)
    return f'<untrusted_content source="{source}">\n{safe}\n</untrusted_content>'
