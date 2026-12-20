from __future__ import annotations

import mimetypes
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

_FALLBACK_DIR = Path(tempfile.gettempdir()) / "aegis_data"
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_./-]{1,512}$")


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


def _r2_config() -> dict[str, str] | None:
    endpoint = os.getenv("R2_ENDPOINT_URL", "").strip()
    key_id = os.getenv("R2_ACCESS_KEY_ID", "").strip()
    secret = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
    bucket = os.getenv("R2_BUCKET", "").strip()
    if endpoint and key_id and secret and bucket:
        return {
            "endpoint_url": endpoint,
            "access_key_id": key_id,
            "secret_access_key": secret,
            "bucket": bucket,
        }
    return None


def storage_backend_mode() -> str:
    """Return 'r2' when Cloudflare R2 env vars are configured, otherwise 'local'."""
    return "r2" if _r2_config() is not None else "local"


def _sanitize_blob_key(key: str) -> str:
    cleaned = (key or "").strip().replace("\\", "/").lstrip("/")
    if not cleaned or "\x00" in cleaned or ".." in cleaned.split("/") or not _SAFE_KEY_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid object storage key '{key}'.")
    return cleaned


@lru_cache(maxsize=2)
def _r2_client(endpoint_url: str, access_key_id: str, secret_access_key: str) -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        region_name="auto",
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
        config=Config(signature_version="s3v4"),
    )


def _local_blob_path(key: str, *, custom_dir: str | Path | None = None) -> Path:
    safe_key = _sanitize_blob_key(key)
    blobs_dir = resolve_data_subdir("blobs", custom_dir=custom_dir)
    dest = (blobs_dir / safe_key).resolve()
    if not dest.is_relative_to(blobs_dir):
        raise ValueError(f"Path traversal blocked for blob key '{key}'.")
    return dest


def blob_media_type(key: str) -> str:
    guessed, _ = mimetypes.guess_type(key)
    return guessed or "application/octet-stream"


def put_blob(
    key: str,
    data: bytes | BinaryIO,
    *,
    content_type: str | None = None,
    custom_dir: str | Path | None = None,
) -> str:
    """Store bytes or stream under key in Cloudflare R2 (or local AEGIS_DATA_DIR/blobs/ fallback)."""
    safe_key = _sanitize_blob_key(key)
    resolved_ctype = content_type or blob_media_type(safe_key)
    cfg = _r2_config() if custom_dir is None else None
    if cfg is not None:
        client = _r2_client(cfg["endpoint_url"], cfg["access_key_id"], cfg["secret_access_key"])
        if isinstance(data, (bytes, bytearray)):
            client.put_object(
                Bucket=cfg["bucket"],
                Key=safe_key,
                Body=bytes(data),
                ContentType=resolved_ctype,
            )
        else:
            client.upload_fileobj(
                data,
                cfg["bucket"],
                safe_key,
                ExtraArgs={"ContentType": resolved_ctype},
            )
        return safe_key

    dest = _local_blob_path(safe_key, custom_dir=custom_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (bytes, bytearray)):
        dest.write_bytes(bytes(data))
    else:
        with open(dest, "wb") as out_f:
            while True:
                chunk = data.read(65536)
                if not chunk:
                    break
                out_f.write(chunk)
    return safe_key


def put_blob_file(
    key: str,
    src_path: str | Path,
    *,
    content_type: str | None = None,
    custom_dir: str | Path | None = None,
) -> str:
    """Stream an existing file directly into R2 or local blobs without loading into RAM."""
    with open(src_path, "rb") as fh:
        return put_blob(key, fh, content_type=content_type, custom_dir=custom_dir)


def get_blob(key: str, *, custom_dir: str | Path | None = None) -> bytes | None:
    """Retrieve object bytes from Cloudflare R2 or local blobs fallback."""
    safe_key = _sanitize_blob_key(key)
    cfg = _r2_config() if custom_dir is None else None
    if cfg is not None:
        client = _r2_client(cfg["endpoint_url"], cfg["access_key_id"], cfg["secret_access_key"])
        try:
            obj = client.get_object(Bucket=cfg["bucket"], Key=safe_key)
            return obj["Body"].read()
        except Exception:
            return None

    src = _local_blob_path(safe_key, custom_dir=custom_dir)
    if not src.is_file():
        return None
    return src.read_bytes()


def delete_blob(key: str, *, custom_dir: str | Path | None = None) -> bool:
    """Delete an object from Cloudflare R2 or local blobs fallback."""
    safe_key = _sanitize_blob_key(key)
    cfg = _r2_config() if custom_dir is None else None
    if cfg is not None:
        client = _r2_client(cfg["endpoint_url"], cfg["access_key_id"], cfg["secret_access_key"])
        try:
            client.delete_object(Bucket=cfg["bucket"], Key=safe_key)
            return True
        except Exception:
            return False

    src = _local_blob_path(safe_key, custom_dir=custom_dir)
    if src.is_file():
        src.unlink(missing_ok=True)
        return True
    return False


def get_download_url(
    key: str,
    *,
    expires_in: int = 300,
    fallback_path: str = "",
) -> str:
    """Return a 5-minute presigned R2 GET URL, or fallback relative route in local mode."""
    safe_key = _sanitize_blob_key(key)
    cfg = _r2_config()
    if cfg is not None:
        client = _r2_client(cfg["endpoint_url"], cfg["access_key_id"], cfg["secret_access_key"])
        return str(
            client.generate_presigned_url(
                "get_object",
                Params={"Bucket": cfg["bucket"], "Key": safe_key},
                ExpiresIn=max(30, min(int(expires_in), 3600)),
            )
        )
    return fallback_path or f"/api/blobs/{safe_key}"
