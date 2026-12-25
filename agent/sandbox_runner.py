"""Isolated Sandbox Runner abstraction for AegisCI.

Supports:
- ModalSandboxRunner: isolated high-RAM microVMs via Modal (active when
  SANDBOX_RUNNER=modal and MODAL_TOKEN_ID + MODAL_TOKEN_SECRET are set).
- LocalSubprocessRunner: automatic local fallback using bounded subprocess
  execution inside the workspace directory.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

MAX_OUTPUT_BYTES = 64 * 1024  # 64 KB cap per stream


def _truncate_text(text: str, limit: int = MAX_OUTPUT_BYTES) -> str:
    if not text:
        return ""
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return text
    kept = encoded[-limit:].decode("utf-8", errors="replace")
    return f"...[truncated to last {limit} bytes]...\n{kept}"


@dataclass
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    runner: str
    network_blocked: bool


class SandboxRunner(ABC):
    """Abstract interface for isolated command execution."""

    runner_name: str = "local"
    network_blocked: bool = False

    @abstractmethod
    def run_command(
        self,
        workspace_dir: Path,
        command: Sequence[str] | str,
        *,
        timeout: int = 120,
        allow_network: bool = False,
        env_overrides: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        """Execute a command against workspace_dir and return bounded output."""

    def cleanup(self) -> None:
        """Optional cleanup hook."""


class LocalSubprocessRunner(SandboxRunner):
    """Safe bounded local subprocess fallback when Modal credentials are unset."""

    runner_name = "local"
    network_blocked = False

    def run_command(
        self,
        workspace_dir: Path,
        command: Sequence[str] | str,
        *,
        timeout: int = 120,
        allow_network: bool = False,
        env_overrides: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        ws = Path(workspace_dir).resolve()
        if not ws.exists():
            return SandboxResult(
                exit_code=1,
                stdout="",
                stderr=f"Workspace directory not found: {ws}",
                runner=self.runner_name,
                network_blocked=False,
            )

        # Strip sensitive host env vars before running untrusted code locally.
        blocked_keys = {
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "ANTHROPIC_API_KEY",
            "DATABASE_URL",
            "R2_SECRET_ACCESS_KEY",
            "R2_ACCESS_KEY_ID",
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "SESSION_SECRET",
            "GITHUB_CLIENT_SECRET",
        }
        clean_env = {k: v for k, v in os.environ.items() if k not in blocked_keys}
        if env_overrides:
            clean_env.update(env_overrides)
        clean_env.setdefault("PYTHONUNBUFFERED", "1")
        clean_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")

        use_shell = isinstance(command, str)
        try:
            proc = subprocess.run(
                command,
                cwd=str(ws),
                env=clean_env,
                shell=use_shell,
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
            )
            return SandboxResult(
                exit_code=proc.returncode,
                stdout=_truncate_text(proc.stdout),
                stderr=_truncate_text(proc.stderr),
                runner=self.runner_name,
                network_blocked=False,
            )
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
            err = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", errors="replace")
            return SandboxResult(
                exit_code=124,
                stdout=_truncate_text(out),
                stderr=_truncate_text(err + f"\nCommand timed out after {timeout}s"),
                runner=self.runner_name,
                network_blocked=False,
            )


class ModalSandboxRunner(SandboxRunner):
    """Isolated high-RAM microVM execution powered by Modal Sandboxes."""

    runner_name = "modal"
    network_blocked = True

    def __init__(
        self,
        app_name: Optional[str] = None,
        cpu: Optional[float] = None,
        memory_mb: Optional[int] = None,
    ) -> None:
        self.app_name = app_name or os.getenv("MODAL_APP_NAME", "aegis-ci-sandboxes")
        self.cpu = float(cpu if cpu is not None else os.getenv("MODAL_CPU", "2.0"))
        self.memory_mb = int(memory_mb if memory_mb is not None else os.getenv("MODAL_MEMORY_MB", "16384"))

    def _pack_workspace_tar(self, workspace_dir: Path, tar_path: Path) -> None:
        skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
        with tarfile.open(tar_path, "w:gz") as tf:
            for root, dirs, files in os.walk(workspace_dir):
                dirs[:] = [d for d in dirs if d not in skip_dirs]
                root_path = Path(root)
                for fname in files:
                    fpath = root_path / fname
                    if not fpath.is_file():
                        continue
                    arcname = fpath.relative_to(workspace_dir).as_posix()
                    tf.add(fpath, arcname=arcname)

    def _make_app_and_image(self):
        import modal  # Lazy import so local dev works without Modal configured

        app = modal.App.lookup(self.app_name, create_if_missing=True)
        image = modal.Image.debian_slim(python_version="3.12").pip_install("pytest", "ruff")
        return modal, app, image

    def run_command(
        self,
        workspace_dir: Path,
        command: Sequence[str] | str,
        *,
        timeout: int = 120,
        allow_network: bool = False,
        env_overrides: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        ws = Path(workspace_dir).resolve()
        if not ws.exists():
            return SandboxResult(
                exit_code=1,
                stdout="",
                stderr=f"Workspace directory not found: {ws}",
                runner=self.runner_name,
                network_blocked=True,
            )

        modal, app, image = self._make_app_and_image()
        allow_dep_install = allow_network and os.getenv("ALLOW_DEP_INSTALL", "false").lower() == "true"

        tmp_tar = Path(tempfile.gettempdir()) / f"aegis_ws_{os.getpid()}_{id(command)}.tar.gz"
        exec_sb = None
        prep_sb = None
        workspace_snapshot = None

        try:
            self._pack_workspace_tar(ws, tmp_tar)
            tar_bytes = tmp_tar.read_bytes()

            # Optional Phase A: restricted dependency install when explicitly enabled
            if allow_dep_install and (ws / "requirements.txt").is_file():
                prep_kwargs: Dict[str, object] = {
                    "app": app,
                    "image": image,
                    "timeout": min(timeout, 120),
                    "cpu": self.cpu,
                    "memory": self.memory_mb,
                }
                if hasattr(modal, "OutboundPolicy") and hasattr(modal, "OutboundRoute"):
                    prep_kwargs["outbound_policy"] = modal.OutboundPolicy(
                        routes=[
                            modal.OutboundRoute.tls(
                                domains=["pypi.org", "files.pythonhosted.org", "registry.npmjs.org"]
                            ),
                            modal.OutboundRoute.any().block(),
                        ]
                    )
                prep_sb = modal.Sandbox.create(**prep_kwargs)
                with prep_sb.open("/tmp/ws.tar.gz", "wb") as f:
                    f.write(tar_bytes)
                prep_sb.exec("sh", "-c", "mkdir -p /workspace && tar -xzf /tmp/ws.tar.gz -C /workspace").wait()
                install_proc = prep_sb.exec(
                    "sh",
                    "-c",
                    "cd /workspace && python -m venv .venv && .venv/bin/pip install --only-binary=:all: -r requirements.txt",
                )
                install_proc.wait()
                if hasattr(prep_sb, "snapshot_directory"):
                    workspace_snapshot = prep_sb.snapshot_directory("/workspace")

            # Phase B: ALWAYS network-blocked execution sandbox with zero host secrets
            exec_kwargs: Dict[str, object] = {
                "app": app,
                "image": image,
                "timeout": timeout,
                "cpu": self.cpu,
                "memory": self.memory_mb,
                "block_network": True,
            }
            exec_sb = modal.Sandbox.create(**exec_kwargs)

            if workspace_snapshot is not None and hasattr(exec_sb, "mount_image"):
                exec_sb.mount_image("/workspace", workspace_snapshot)
            else:
                with exec_sb.open("/tmp/ws.tar.gz", "wb") as f:
                    f.write(tar_bytes)
                exec_sb.exec("sh", "-c", "mkdir -p /workspace && tar -xzf /tmp/ws.tar.gz -C /workspace").wait()

            env_prefix = ""
            if env_overrides:
                safe_pairs = [f"{k}={v}" for k, v in env_overrides.items()]
                env_prefix = " ".join(safe_pairs) + " "

            cmd_str = command if isinstance(command, str) else " ".join(command)
            full_cmd = f"cd /workspace && if [ -x .venv/bin/python ]; then PATH=/workspace/.venv/bin:$PATH; fi; {env_prefix}{cmd_str}"
            proc = exec_sb.exec("sh", "-c", full_cmd)
            proc.wait()

            stdout = proc.stdout.read() if hasattr(proc.stdout, "read") else ""
            stderr = proc.stderr.read() if hasattr(proc.stderr, "read") else ""
            return SandboxResult(
                exit_code=int(proc.returncode or 0),
                stdout=_truncate_text(stdout),
                stderr=_truncate_text(stderr),
                runner=self.runner_name,
                network_blocked=True,
            )
        finally:
            if prep_sb is not None:
                try:
                    prep_sb.terminate()
                except Exception:
                    pass
            if exec_sb is not None:
                try:
                    exec_sb.terminate()
                except Exception:
                    pass
            try:
                tmp_tar.unlink(missing_ok=True)
            except Exception:
                pass


def sandbox_runner_mode() -> str:
    """Return active sandbox runner mode ('modal' or 'local') without leaking credentials."""
    want_modal = os.getenv("SANDBOX_RUNNER", "local").strip().lower() == "modal"
    has_creds = bool(os.getenv("MODAL_TOKEN_ID", "").strip() and os.getenv("MODAL_TOKEN_SECRET", "").strip())
    return "modal" if (want_modal and has_creds) else "local"


def get_sandbox_runner() -> SandboxRunner:
    """Factory returning ModalSandboxRunner when configured, else LocalSubprocessRunner."""
    if sandbox_runner_mode() == "modal":
        return ModalSandboxRunner()
    return LocalSubprocessRunner()


def run_sandbox_command(
    workspace_dir: Path,
    command: Sequence[str] | str,
    *,
    timeout: int = 120,
    allow_network: bool = False,
) -> SandboxResult:
    runner = get_sandbox_runner()
    try:
        return runner.run_command(
            workspace_dir,
            command,
            timeout=timeout,
            allow_network=allow_network,
        )
    finally:
        runner.cleanup()
