"""Shared redaction for secrets persisted or emitted by application diagnostics."""

import re


_PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_KNOWN_TOKEN_PATTERN = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AIza[A-Za-z0-9_-]{30,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16})\b"
)
_CREDENTIAL_ASSIGNMENT_PATTERN = re.compile(
    r"(?i)(\b(?:password|passwd|token|access[_-]?token|api[_-]?key|"
    r"client[_-]?secret|secret|database[_-]?url)\b\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)


def redact_sensitive_text(text: str) -> str:
    """Mask recognized private keys, common tokens, and credential assignments."""
    text = _PRIVATE_KEY_PATTERN.sub("[REDACTED]", text)
    text = _KNOWN_TOKEN_PATTERN.sub("[REDACTED]", text)
    return _CREDENTIAL_ASSIGNMENT_PATTERN.sub(r"\1[REDACTED]", text)
