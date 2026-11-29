"""Security helpers used by NIGHT CITY tools."""
from __future__ import annotations
import re
from pathlib import Path

_SECRET_NAMES = {".env", ".env.local", ".env.production", "secrets.txt", "credentials.json"}
_SECRET_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}

def is_sensitive_path(path: str | Path) -> bool:
    p = Path(path)
    parts = {part.lower() for part in p.parts}
    name = p.name.lower()
    return bool(parts & _SECRET_NAMES) or name in _SECRET_NAMES or name.endswith(tuple(_SECRET_SUFFIXES)) or name in {"id_rsa", "id_ed25519"}

def workspace_path(raw: str | Path, workspace: str | Path) -> Path:
    root = Path(workspace).expanduser().resolve()
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path is outside NIGHT CITY workspace: {candidate}") from exc
    return candidate

def valid_package_spec(value: str) -> bool:
    # Deliberately allow only a conservative pip/npm package token, no shell syntax.
    return bool(value) and len(value) <= 160 and re.fullmatch(r"(?:@[A-Za-z0-9_.-]+/)?[A-Za-z0-9][A-Za-z0-9_.-]*(?:[<>=!~]{1,2}[A-Za-z0-9.*+_-]+)?", value) is not None and not value.startswith(("-", ".", "/"))
