from __future__ import annotations

import os
import tempfile
from pathlib import Path

_FALLBACK_DIR = Path(tempfile.gettempdir()) / "aegis_data"


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".aegis_write_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def get_data_dir(custom_dir: str | Path | None = None) -> Path:
    """Return a verified writable base data directory, falling back to temp if needed."""
    if custom_dir is not None:
        preferred = Path(custom_dir).resolve()
        if _is_writable_dir(preferred):
            return preferred
        if _is_writable_dir(_FALLBACK_DIR):
            return _FALLBACK_DIR.resolve()
        return preferred

    configured = os.getenv("AEGIS_DATA_DIR", "").strip()
    preferred = Path(configured or "data").resolve()
    if _is_writable_dir(preferred):
        return preferred
    _FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
    return _FALLBACK_DIR.resolve()


def resolve_storage_path(env_var: str, default_filename: str) -> str:
    """Resolve a configured DB path or place default filenames inside writable get_data_dir()."""
    raw = os.getenv(env_var, "").strip()
    if raw:
        candidate = Path(raw)
        if candidate.is_absolute():
            if _is_writable_dir(candidate.parent):
                return str(candidate)
            return str(get_data_dir() / candidate.name)
        target = get_data_dir() / candidate.name
        return str(target)
    return str(get_data_dir() / default_filename)


def resolve_data_subdir(name: str, custom_dir: str | Path | None = None) -> Path:
    """Return a verified writable subdirectory inside the data directory."""
    base = get_data_dir(custom_dir)
    sub = (base / name).resolve()
    if not sub.is_relative_to(base):
        raise ValueError(f"Invalid subdirectory name '{name}'.")
    sub.mkdir(parents=True, exist_ok=True)
    return sub
