"""Device selection, environment metadata, and source fingerprints."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PACKAGE_DIR = Path(__file__).resolve().parent


def resolve_device(requested: str) -> torch.device:
    """Resolve ``auto``/``xpu``/``cpu`` to a real torch device.

    ``auto`` prefers the Intel XPU backend when it is available, which is the
    primary device for this experiment; CPU remains the supported fallback.
    """

    if requested not in ("auto", "xpu", "cpu"):
        raise ValueError(f"unknown device {requested!r}; choose auto, xpu, or cpu")
    xpu_available = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "auto":
        return torch.device("xpu" if xpu_available else "cpu")
    if not xpu_available:
        raise RuntimeError(
            "device 'xpu' was requested but torch.xpu.is_available() is False"
        )
    return torch.device("xpu")


def environment_info(device: torch.device) -> dict[str, Any]:
    """Collect the small environment record stored in run manifests."""

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": sys.platform,
        "device_type": device.type,
    }
    if device.type == "xpu":
        info["device_name"] = torch.xpu.get_device_name(torch.xpu.current_device())
        info["device_count"] = torch.xpu.device_count()
    elif device.type == "cpu":
        info["device_name"] = "cpu"
    return info


def git_info() -> dict[str, Any]:
    """Return the repository revision and whether the whole worktree is clean."""

    def run_git(arguments: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *arguments],
            cwd=EXPERIMENT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )

    revision = run_git(["rev-parse", "HEAD"])
    status = run_git(["status", "--porcelain"])
    return {
        "revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "clean": status.returncode == 0 and not status.stdout.strip(),
    }


def code_digest() -> str:
    """Hash the experiment's Python source so checkpoints reject code changes.

    This is deliberately about our training source, not Git metadata: resuming
    after editing any module must fail rather than silently mix revisions.
    """

    files = [EXPERIMENT_DIR / "main.py", *sorted(PACKAGE_DIR.glob("*.py"))]
    digest = hashlib.sha256()
    for path in files:
        if not path.is_file():
            continue
        digest.update(path.relative_to(EXPERIMENT_DIR).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def display_path(path: Path) -> str:
    """Prefer project-relative paths in manifests; keep absolute paths otherwise."""

    resolved = path.resolve()
    try:
        return resolved.relative_to(EXPERIMENT_DIR).as_posix()
    except ValueError:
        return resolved.as_posix()


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
