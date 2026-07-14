"""Model weight path resolution."""

from __future__ import annotations

import os
from pathlib import Path

# Repository-root models/ directory when running from a source checkout.
_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.getenv("FALLDOWN_CASCADE_MODEL_DIR")
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    dirs.extend([
        _MODELS_DIR,
        Path.cwd() / "models",
        Path.cwd(),
    ])

    unique: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        try:
            key = d.resolve()
        except OSError:
            key = d
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def resolve_weight(name: str) -> Path:
    """Resolve a model weight by absolute path, relative path, or configured model dir."""
    direct = Path(name).expanduser()
    if direct.exists():
        return direct
    for d in _candidate_dirs():
        p = d / name
        if p.exists():
            return p
    searched = "\n  - ".join(str(d) for d in _candidate_dirs())
    raise FileNotFoundError(
        f"Weight not found: {name}\n"
        f"Searched:\n  - {searched}\n"
        "Set FALLDOWN_CASCADE_MODEL_DIR, pass an absolute --model path, "
        "or place the file in ./models/."
    )


def try_resolve_weight(name: str) -> Path | None:
    """Like `resolve_weight`, but return None so callers may fall back to auto-downloads."""
    try:
        return resolve_weight(name)
    except FileNotFoundError:
        return None
